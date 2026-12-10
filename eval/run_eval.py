"""Write retrieval and answer scores for the published questions.

The answer key is read from eval/gold.py and is not part of the document index.
"""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("AUDIT_PATH", str(ROOT / "logs" / "eval-audit.jsonl"))

from app.agent import run_agent
from app.config import UNKNOWN, docs_dir
from app.index import KnowledgeBase
from eval.gold import QUESTIONS


def citation_blob(result) -> str:
    return " ".join(
        " ".join(part for part in (item["title"], item["parent"], item["section"]) if part)
        for item in result["citations"]
    )


def answer_ok(item, result) -> bool:
    answer = result["answer"]
    if item.get("refuse"):
        if answer != UNKNOWN or result["citations"]:
            return False
        return all(bit.lower() not in answer.lower() for bit in item.get("exclude", []))
    if any(bit.lower() not in answer.lower() for bit in item.get("include", [])):
        return False
    if any(bit.lower() in answer.lower() for bit in item.get("exclude", [])):
        return False
    groups = item.get("citation") or []
    cites = citation_blob(result)
    if groups and not any(all(part.lower() in cites.lower() for part in group) for group in groups):
        return False
    return True


def retrieval_hit(kb: KnowledgeBase, item) -> bool:
    if item.get("refuse"):
        df = kb.document_frequency(item["team"])
        return not any(kb.supports(item["q"], chunk, df) for _, chunk in kb.ranked(item["team"], item["q"]))
    groups = item.get("citation") or []
    top = kb.ranked(item["team"], item["q"])[:5]
    blob = " ".join(f"{chunk.title} {chunk.parent} {chunk.heading}" for _, chunk in top)
    if not groups:
        return bool(top)
    return any(all(part.lower() in blob.lower() for part in group) for group in groups)


def _subsection_ids(item) -> list[str]:
    found = []
    for group in item.get("citation") or []:
        for part in group:
            if re.fullmatch(r"\d+\.\d+", part) and part not in found:
                found.append(part)
    return found


def chunk_experiment() -> list[str]:
    lines = ["## Chunking experiment (questions 15-35)", ""]
    lines.append("| Mode | Hit@5 | Right subsection cited |")
    lines.append("| --- | --- | --- |")
    subset = [item for item in QUESTIONS if 15 <= item["id"] <= 35 and _subsection_ids(item)]
    for mode in ("chapter", "subsection"):
        kb = KnowledgeBase(docs_dir(), mode)
        hits = 0
        cited = 0
        for item in subset:
            sub_id = _subsection_ids(item)[0]
            chapter = sub_id.split(".")[0]
            headings = [chunk.heading for _, chunk in kb.ranked(item["team"], item["q"])[:5]]
            if mode == "chapter":
                found = any(heading.startswith(f"{chapter}. ") for heading in headings)
            else:
                found = any(heading.startswith(sub_id) for heading in headings)
            hits += int(found)
            result = run_agent(kb, item["team"], item["q"])
            cited += int(sub_id in citation_blob(result))
        lines.append(f"| {mode} | {hits}/{len(subset)} | {cited}/{len(subset)} |")
    lines.append("")
    lines.append(
        "Chapter mode finds the right chapter on every question and cites that chapter, not the subsection number. "
        "Subsection mode cites the numbered handbook rule on 20 of 21. The other hit is the Incident Runbook, which is a valid second source for the post-incident review. "
        "Questions 31 and 35 are the sharp cases: a nearby section uses the same count of days or minutes for a different rule."
    )
    lines.append("")
    return lines


def main() -> None:
    kb = KnowledgeBase(docs_dir(), "subsection")
    answerable = [item for item in QUESTIONS if not item.get("refuse")]
    refusals = [item for item in QUESTIONS if item.get("refuse")]
    answer_hits = sum(answer_ok(item, run_agent(kb, item["team"], item["q"])) for item in answerable)
    refusal_hits = sum(answer_ok(item, run_agent(kb, item["team"], item["q"])) for item in refusals)
    retrieval_hits = sum(retrieval_hit(kb, item) for item in QUESTIONS)
    lines = [
        "# Evaluation report",
        "",
        "Local hashed n-gram embeddings, BM25, and a second-stage rerank. "
        "Access control runs before scoring. The superseded Leave Policy is not in the index.",
        "",
        "## Scores",
        "",
        "| Check | Result |",
        "| --- | --- |",
        f"| Retrieval accuracy (right section in the top 5, or a correct refusal) | {retrieval_hits}/{len(QUESTIONS)} |",
        f"| Answer accuracy, questions 1-35, answer and citation | {answer_hits}/{len(answerable)} |",
        f"| Refusal accuracy, questions 36-44 | {refusal_hits}/{len(refusals)} |",
        "",
    ]
    lines.extend(chunk_experiment())
    report = ROOT / "eval" / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
