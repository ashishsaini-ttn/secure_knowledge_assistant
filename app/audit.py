import json
import threading
from datetime import datetime, timezone

from app.config import audit_path

_lock = threading.Lock()


def log_call(team: str, tool: str, query: str, outcome: str) -> None:
    """One line per user call. Never store the API key or document text."""
    path = audit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "team": team,
        "tool": tool,
        "query": query[:500],
        "outcome": outcome,
    }
    line = json.dumps(record, ensure_ascii=True)
    with _lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
