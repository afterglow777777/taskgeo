"""Isolated v2.2.1 overlay; frozen v2.1/tool/sweep sources remain read-only."""
from pathlib import Path
__path__.append(str(Path(__file__).resolve().parents[3] / "contract_v2"))
