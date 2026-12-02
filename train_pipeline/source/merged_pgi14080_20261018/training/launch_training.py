"""Background finite S4/S7 chain: one cost meter per precheck/phase, no retry."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "training"

from .contract import FINAL_PHASE, PHASES, RICH_PHASES, read_json, require, sha, validate_plan, write_json


def identity(pid):
    path = Path("/proc") / str(pid)
    stat = (path / "stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=pid, start_tick=int(stat[19]), argv=(path / "cmdline").read_bytes().decode().split("\0")[:-1],
                boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def existing_tags(ledger):
    if not Path(ledger).is_file():
        return set()
    with Path(ledger).open(encoding="utf-8") as stream:
        return {json.loads(line).get("tag") for line in stream if line.strip()}


def execute(args):
    plan = read_json(args.plan)
    validate_plan(plan)
    out = Path(plan["output"])
    require(out.is_dir() and not (out / "CHAIN_TERMINAL.json").exists(), "chain already ended")
    try:
        for phase in ("precheck", *PHASES):
            tag = args.tag_prefix + "_" + phase
            require(tag not in existing_tags(args.ledger), "already consumed cost tag; never retry")
            intent = out / (phase + "_INTENT.json")
            child = [sys.executable, "-B", "-u", str(Path(__file__).with_name("run_stage.py")),
                     "precheck" if phase == "precheck" else "run", "--plan", args.plan,
                     "--precheck", str(out / "INPUT_PRECHECK.json"), "--tag", tag]
            if phase != "precheck":
                child.extend(["--phase", phase])
            command = [sys.executable, "-B", args.cost_meter, "run", "--tag", tag,
                       "--kind", "generate" if phase == "precheck" else "train", "--ledger", args.ledger,
                       "--note", "Paradigm aligned finite complete-epoch phase; no test-result selection; shared GPU telemetry.",
                       "--", *child]
            write_json(intent, dict(command=command, plan_sha256=sha(args.plan)), exclusive=True)
            with (out / (phase + ".log")).open("xb") as stream:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                write_json(out / (phase + "_PROCESS.json"), identity(process.pid), exclusive=True)
                code = process.wait()
            require(code == 0, "phase failed; no automatic resubmission: " + phase)
            if phase != "precheck":
                result = read_json(out / phase / "TERMINAL.json")
                require(result["status"] == "COMPLETE", "phase lacks complete terminal")
        write_json(out / "CHAIN_TERMINAL.json", dict(status="TRAINED_PENDING_ROOT_FINAL_VERIFY",
                   plan_sha256=sha(args.plan), phases=list(PHASES), gate_receipt_sha256=sha(args.gate_receipt),
                   final_sha256=sha(out / FINAL_PHASE / "final.pt")), exclusive=True)
    except BaseException:
        write_json(out / "CHAIN_STOPPED.json", dict(status="FAILED", error=traceback.format_exc(),
                   plan_sha256=sha(args.plan)), exclusive=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("launch", "sequence"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--gate-receipt", required=True)
    parser.add_argument("--cost-meter", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--tag-prefix", required=True)
    args = parser.parse_args()
    require(sys.platform == "linux", "formal launch only on intended Linux server")
    plan = read_json(args.plan)
    validate_plan(plan)
    gate = read_json(args.gate_receipt)
    require(gate.get("passed") is True and gate.get("gate") == "USER_TRAIN_ONLY"
            and gate.get("evaluation_authorized") is False,
            "explicit user train-only authorization and input checks required")
    require(gate.get("plan_sha256") == sha(args.plan), "gate must bind the actual complete-epoch plan")
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    require(hard == resource.RLIM_INFINITY or hard >= 65536, "FD hard limit below 65536")
    resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))
    if args.command == "sequence":
        execute(args)
        return
    out = Path(plan["output"])
    require(not out.exists(), "output directory already consumed")
    for phase in ("precheck", *PHASES):
        require(args.tag_prefix + "_" + phase not in existing_tags(args.ledger), "tag already exists")
    out.mkdir(parents=True)
    command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "sequence",
               "--plan", args.plan, "--gate-receipt", args.gate_receipt, "--cost-meter", args.cost_meter,
               "--ledger", args.ledger, "--tag-prefix", args.tag_prefix]
    with (out / "CHAIN.log").open("xb") as stream:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        record = identity(process.pid)
    record.update(command=command, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  plan_sha256=sha(args.plan), gate_sha256=sha(args.gate_receipt), fd_soft_limit=65536)
    write_json(out / "LAUNCH.json", record, exclusive=True)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
