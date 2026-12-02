# -*- coding: utf-8 -*-
"""Read live process identity and newest bounded benchmark report only."""
import json
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
name='matched_eight'
process_path=HERE/(name+'.process.json')
record=json.loads(process_path.read_text()) if process_path.exists() else {}
pid=record.get('pid')
proc=Path('/proc')/str(pid) if pid else None
cmdline=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace') if proc and (proc/'cmdline').exists() else None
alive=bool(cmdline and str(HERE/'benchmark_acceleration.py') in cmdline)
path=HERE/(name+'.json')
report=json.loads(path.read_text()) if path.exists() else {}
print(json.dumps(dict(checked=time.time(),pid=pid,matching_process_alive=alive,cmdline=cmdline,
    report_mtime=path.stat().st_mtime if path.exists() else None,status=report.get('status'),
    records=len(report.get('records',[])),current=report.get('current'),error=report.get('error'),
    last_records=[dict(configuration=r['configuration'],case=r['case'],repeat=r['repeat'],
                       elapsed_s=r['elapsed_s'],passed=r['agreement']['passed'],
                       sampler=r.get('backend_counts',{}).get('sampler')) for r in report.get('records',[])[-4:]]),indent=2))
