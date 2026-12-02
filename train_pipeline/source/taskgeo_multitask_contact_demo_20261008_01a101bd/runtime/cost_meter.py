#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Record elapsed time, processor usage, estimated energy and emissions."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

GRID_KGCO2_PER_KWH = 0.5703

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8')
    except (AttributeError, OSError):
        pass
CPU_W_PER_VCPU = 3.4


def _cpu_model() -> str:
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unknown'


def _children_cpu_s():
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        return ru.ru_utime + ru.ru_stime
    except (ImportError, AttributeError):
        return None


def _gpu_query():
    """Return GPU index, name, watts, utilization and memory, or an empty list if unavailable."""
    if not shutil.which('nvidia-smi'):
        return []
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,name,power.draw,utilization.gpu,memory.used',
                              '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 5:
            continue
        try:
            rows.append((int(parts[0]), parts[1], float(parts[2]), float(parts[3]), float(parts[4])))
        except ValueError:
            continue
    return rows


class _GpuSampler(threading.Thread):
    def __init__(self, interval: float, gpu_index):
        super().__init__(daemon=True)
        self.interval, self.gpu_index = interval, gpu_index
        self.energy_wh = 0.0
        self.util, self.mem, self.names = [], [], set()
        self._halt = threading.Event()

    def run(self):
        last = time.time()
        while not self._halt.is_set():
            rows = _gpu_query()
            now = time.time()
            dt = now - last
            last = now
            sel = [r for r in rows if self.gpu_index is None or r[0] == self.gpu_index]
            if sel:
                self.energy_wh += sum(r[2] for r in sel) * dt / 3600.0
                self.util.append(sum(r[3] for r in sel) / len(sel))
                self.mem.append(max(r[4] for r in sel))
                self.names.update(r[1] for r in sel)
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()


def _count_point_clouds(d):
    if not d:
        return None
    p = Path(d) / 'pairs.json'
    if p.is_file():
        try:
            recs = json.loads(p.read_text(encoding='utf-8'))['records']
            return sum(1 for r in recs if not r.get('status'))
        except (OSError, ValueError, KeyError):
            pass
    pairs = Path(d) / 'pairs'
    return sum(1 for _ in pairs.glob('*.npz')) if pairs.is_dir() else None


def _append(ledger, row):
    Path(ledger).parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def cmd_run(a):
    if not a.cmd:
        sys.exit('Provide a command after --')
    cmd = a.cmd[1:] if a.cmd[0] == '--' else a.cmd
    sampler = _GpuSampler(a.interval, a.gpu_index)
    cpu0 = _children_cpu_s()
    t0 = time.time()
    sampler.start()
    rc = subprocess.call(cmd)
    t1 = time.time()
    sampler.stop()
    sampler.join(timeout=a.interval + 5)
    cpu1 = _children_cpu_s()
    util = sampler.util
    row = {'tag': a.tag, 'kind': a.kind, 'host': socket.gethostname(), 'cpu_model': _cpu_model(),
           'gpu_model': sorted(sampler.names), 'start': time.strftime('%F %T', time.localtime(t0)),
           'wall_h': (t1 - t0) / 3600.0,
           'cpu_h': None if cpu0 is None or cpu1 is None else (cpu1 - cpu0) / 3600.0,
           'gpu_energy_kwh_measured': sampler.energy_wh / 1000.0 if util else None,
           'gpu_util_mean_pct': sum(util) / len(util) if util else None,
           'gpu_mem_peak_mib': max(sampler.mem) if sampler.mem else None,

           'gpu_h': (t1 - t0) / 3600.0 if util and sum(util) / len(util) > 5 else 0.0,
           'n_point_clouds': _count_point_clouds(a.count_dir), 'exit_code': rc,
           'measured': True, 'note': a.note, 'cmd': ' '.join(cmd)[:500]}
    _append(a.ledger, row)
    print(f"[cost] {a.tag}: wall {row['wall_h']:.2f} h, cpu {row['cpu_h'] if row['cpu_h'] is None else round(row['cpu_h'], 2)} h, "
          f"gpu {row['gpu_energy_kwh_measured']} kWh -> {a.ledger}", flush=True)
    sys.exit(rc)


def cmd_add(a):
    row = {'tag': a.tag, 'kind': a.kind, 'start': a.start, 'wall_h': a.wall_h, 'cpu_h': a.cpu_h,
           'gpu_h': a.gpu_h, 'gpu_energy_kwh_measured': a.gpu_kwh, 'gpu_util_mean_pct': None,
           'n_point_clouds': a.n_point_clouds, 'cpu_model': a.cpu_model, 'gpu_model': [a.gpu_model] if a.gpu_model else [],
           'exit_code': 0, 'measured': False, 'note': a.note}
    _append(a.ledger, row)
    print(f'[cost] Record estimate {a.tag} in {a.ledger}')


def cmd_report(a):
    rows = [json.loads(l) for l in Path(a.ledger).read_text(encoding='utf-8').splitlines() if l.strip()]
    out, tot = [], {'cpu_h': 0.0, 'gpu_h': 0.0, 'kwh': 0.0, 'co2': 0.0}
    for r in rows:
        cpu_h = r.get('cpu_h') or 0.0
        gpu_kwh = r.get('gpu_energy_kwh_measured')
        gpu_est = gpu_kwh is None and (r.get('gpu_h') or 0) > 0
        if gpu_est:
            gpu_kwh = (r.get('gpu_h') or 0.0) * a.gpu_w_est / 1000.0
        cpu_kwh = cpu_h * a.cpu_w_per_vcpu / 1000.0
        kwh = (cpu_kwh + (gpu_kwh or 0.0)) * a.pue
        co2 = kwh * a.grid
        npc = r.get('n_point_clouds')
        per_k = (f'{1000 * cpu_h / npc:.2f} CPU·h / {1000 * co2 / npc:.3f} kg' if npc else '')
        out.append(f"| {r['tag']} | {r.get('kind', '')} | {r.get('wall_h', 0):.2f} | {cpu_h:.1f} | {r.get('gpu_h') or 0:.2f} | "
                   f"{(gpu_kwh or 0):.2f}{'*' if gpu_est else ''} | {cpu_kwh:.2f} | {kwh:.2f} | {co2:.2f} | "
                   f"{npc or ''} | {per_k} | {'Measured' if r.get('measured') else 'Estimated'} |")
        tot['cpu_h'] += cpu_h; tot['gpu_h'] += r.get('gpu_h') or 0.0; tot['kwh'] += kwh; tot['co2'] += co2
    md = ['# Compute, energy and emissions', '',
          f'Assumptions: CPU {a.cpu_w_per_vcpu} W/vCPU (TDP). Unmetered GPU power is estimated at {a.gpu_w_est} W (*). '
          f'PUE {a.pue}; electricity {a.grid} kg CO2e/kWh.', '',
          '| Task | Type | Wall h | CPU h | GPU h | GPU kWh | CPU kWh | Total kWh | kg CO2e | Point clouds | Per 1,000 | Source |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|', *out,
          f"| **Total** | | | {tot['cpu_h']:.1f} | {tot['gpu_h']:.2f} | | | {tot['kwh']:.2f} | {tot['co2']:.2f} | | | |"]
    text = '\n'.join(md) + '\n'
    if a.md:
        Path(a.md).write_text(text, encoding='utf-8')
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd_name', required=True)
    r = sub.add_parser('run')
    r.add_argument('--tag', required=True)
    r.add_argument('--kind', choices=['generate', 'train', 'eval', 'other'], default='other')
    r.add_argument('--ledger', default=os.environ.get('COST_LEDGER', 'artifacts/cost_ledger.jsonl'))
    r.add_argument('--count-dir', default=None, help='Generated data directory used to count the final point clouds')
    r.add_argument('--gpu-index', type=int, default=None, help='Integrate power on this GPU only; defaults to all GPUs')
    r.add_argument('--interval', type=float, default=5.0)
    r.add_argument('--note', default='')
    r.add_argument('cmd', nargs=argparse.REMAINDER)
    d = sub.add_parser('add')
    d.add_argument('--tag', required=True)
    d.add_argument('--kind', choices=['generate', 'train', 'eval', 'other'], default='other')
    d.add_argument('--ledger', default=os.environ.get('COST_LEDGER', 'artifacts/cost_ledger.jsonl'))
    d.add_argument('--start', default='')
    d.add_argument('--wall-h', type=float, required=True)
    d.add_argument('--cpu-h', type=float, default=None)
    d.add_argument('--gpu-h', type=float, default=0.0)
    d.add_argument('--gpu-kwh', type=float, default=None)
    d.add_argument('--n-point-clouds', type=int, default=None)
    d.add_argument('--cpu-model', default='')
    d.add_argument('--gpu-model', default='')
    d.add_argument('--note', default='')
    p = sub.add_parser('report')
    p.add_argument('--ledger', default=os.environ.get('COST_LEDGER', 'artifacts/cost_ledger.jsonl'))
    p.add_argument('--md', default=None)
    p.add_argument('--grid', type=float, default=GRID_KGCO2_PER_KWH, help='kgCO2e/kWh')
    p.add_argument('--cpu-w-per-vcpu', type=float, default=CPU_W_PER_VCPU)
    p.add_argument('--gpu-w-est', type=float, default=300.0, help='Estimated mean GPU power when telemetry is absent (W)')
    p.add_argument('--pue', type=float, default=1.0)
    a = ap.parse_args()
    {'run': cmd_run, 'add': cmd_add, 'report': cmd_report}[a.cmd_name](a)


if __name__ == '__main__':
    main()
