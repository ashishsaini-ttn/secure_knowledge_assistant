import hashlib
import time

from app.audit import log_call
from app.agent import run_agent
from app.config import UNKNOWN
from app.index import KnowledgeBase


def ask(kb: KnowledgeBase, team: str, question: str) -> dict:
    result = run_agent(kb, team, question)
    outcome = "refused" if result["answer"] == UNKNOWN else "answered"
    log_call(team, "ask", question, outcome)
    return result


def search_knowledge(kb: KnowledgeBase, team: str, query: str) -> dict:
    df = kb.document_frequency(team)
    results = []
    for score, chunk in kb.ranked(team, query):
        if not kb.supports(query, chunk, df):
            continue
        results.append(
            {
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "section": chunk.heading,
                "parent": chunk.parent,
                "snippet": kb.best_sentence(query, chunk, df),
                "score": round(score, 4),
            }
        )
        if len(results) == 5:
            break
    if not results:
        log_call(team, "search_knowledge", query, "not_found")
        return {"message": UNKNOWN}
    log_call(team, "search_knowledge", query, "found")
    return {"results": results}


def get_document_section(kb: KnowledgeBase, team: str, doc_id: str, section: str) -> dict:
    """Missing and forbidden documents share one message, status, and timing."""
    started = time.perf_counter()
    for document in kb.all_documents:
        hashlib.sha256(document.doc_id.encode("utf-8")).hexdigest()
    chunk = kb.find_section(team, doc_id, section)
    if chunk is None:
        payload = {"message": UNKNOWN}
        outcome = "not_found"
    else:
        payload = {
            "doc_id": chunk.doc_id,
            "title": chunk.title,
            "section": chunk.heading,
            "version": chunk.version,
            "text": chunk.text,
        }
        outcome = "found"
    remaining = 0.04 - (time.perf_counter() - started)
    if remaining > 0:
        time.sleep(remaining)
    log_call(team, "get_document_section", f"{doc_id} {section}", outcome)
    return payload


def list_sources(kb: KnowledgeBase, team: str) -> dict:
    from app.auth import can_see

    sources = [
        {
            "doc_id": document.doc_id,
            "title": document.title,
            "team": document.team,
            "date": document.date,
            "version": document.version,
        }
        for document in kb.documents
        if can_see(team, document.team)
    ]
    sources.sort(key=lambda item: item["title"])
    log_call(team, "list_sources", "", "listed")
    return {"sources": sources}
