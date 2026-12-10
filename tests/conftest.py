import os
from pathlib import Path

AUDIT = Path(__file__).resolve().parents[1] / "logs" / "pytest-audit.jsonl"
AUDIT.parent.mkdir(parents=True, exist_ok=True)
AUDIT.write_text("", encoding="utf-8")
os.environ["AUDIT_PATH"] = str(AUDIT)
