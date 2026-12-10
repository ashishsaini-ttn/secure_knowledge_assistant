import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

UNKNOWN = "I don't know"

# Demo keys named by the assignment. Revoked and unknown keys both fail closed.
API_KEYS = {
    "hr_key": {"team": "hr", "revoked": False},
    "finance_key": {"team": "finance", "revoked": False},
    "general_key": {"team": "general", "revoked": False},
    "revoked_key": {"team": "hr", "revoked": True},
}


def docs_dir() -> Path:
    return Path(os.environ.get("DOCS_DIR", ROOT / "data" / "docs"))


def audit_path() -> Path:
    return Path(os.environ.get("AUDIT_PATH", ROOT / "logs" / "audit.jsonl"))


def chunk_mode() -> str:
    mode = os.environ.get("CHUNK_MODE", "subsection").strip().lower()
    return mode if mode in {"subsection", "chapter"} else "subsection"


def use_llm() -> bool:
    return os.environ.get("USE_LLM", "0") == "1"
