"""S3's one finite 8-base run; outer controller meters this whole operation once."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .gates import pilot_report
from .generate import generate
from .reference import json_write

PILOT_BASES = {"train": ["base_01000", "base_01001", "base_01002", "base_01003"],
               "val": ["base_50000", "base_50001", "base_50002", "base_50003"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--s2-report", required=True)
    parser.add_argument("--settings")
    parser.add_argument("--repair-index", type=int, default=0)
    args = parser.parse_args(argv)
    s2 = json.loads(Path(args.s2_report).read_text(encoding="utf-8-sig"))
    if s2.get("status") != "PASS": raise RuntimeError("Pilot cannot start before actual S2 PASS")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()): raise ValueError("Pilot output already consumed")
    out.mkdir(parents=True)
    json_write(out / "PILOT_BASES.json", PILOT_BASES)
    generate(PILOT_BASES, out / "data", settings_path=args.settings, artifact_bases=8)
    subprocess.run([sys.executable, "-m", "labels.tip_labels", "--data-root", str(out / "data")], check=True)
    result = pilot_report(out / "data", args.s2_report, out / "gate", args.repair_index)
    raise SystemExit(0 if result["status"] == "PASS" else 2)


if __name__ == "__main__": main()
