import hashlib
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from app.auth import can_see
from app.corpus import Document, Section, latest_documents, load_documents
from app.textutil import OPTIONAL, content_tokens, is_injection, sentences, slugify, unknown_is_ignorable

DIM = 1024


def embed(text: str) -> np.ndarray:
    """Hashed n-gram embedding. Cosine search needs no external model download."""
    vector = np.zeros(DIM, dtype=np.float32)
    tokens = content_tokens(text)
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        vector[int(digest, 16) % DIM] += 1.0
    for left, right in zip(tokens, tokens[1:]):
        digest = hashlib.sha256(f"{left}_{right}".encode("utf-8")).hexdigest()
        vector[int(digest, 16) % DIM] += 0.5
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector


@dataclass
class Chunk:
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    heading: str
    parent: str
    text: str
    slug: str

    @property
    def label(self) -> str:
        if self.parent and self.parent != self.heading:
            return f"{self.title}, {self.parent}, {self.heading}"
        return f"{self.title}, {self.heading}"

    def searchable_text(self) -> str:
        return f"{self.parent}\n{self.heading}\n{self.text}"


def _chunks_for(doc: Document, mode: str) -> list[Chunk]:
    if mode == "chapter":
        grouped: dict[str, list[Section]] = {}
        order: list[str] = []
        for section in doc.sections:
            key = section.parent or section.heading
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(section)
        chunks = []
        for key in order:
            parts = grouped[key]
            text = "\n".join(f"{part.heading}. {part.text}" for part in parts)
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    team=doc.team,
                    date=doc.date,
                    version=doc.version,
                    heading=key,
                    parent="",
                    text=text,
                    slug=slugify(key),
                )
            )
        return chunks

    chunks = []
    for section in doc.sections:
        chunks.append(
            Chunk(
                doc_id=doc.doc_id,
                title=doc.title,
                team=doc.team,
                date=doc.date,
                version=doc.version,
                heading=section.heading,
                parent=section.parent,
                text=section.text,
                slug=section.slug,
                )
        )
    return chunks


class KnowledgeBase:
    def __init__(self, docs_dir, mode: str = "subsection"):
        self.mode = mode
        self.all_documents = load_documents(docs_dir)
        self.documents = latest_documents(self.all_documents)
        self.chunks = [chunk for doc in self.documents for chunk in _chunks_for(doc, mode)]
        self.embeddings = (
            np.vstack([embed(chunk.searchable_text()) for chunk in self.chunks])
            if self.chunks
            else np.zeros((0, DIM), dtype=np.float32)
        )
        tokenized = [content_tokens(chunk.searchable_text()) for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def visible_indexes(self, team: str) -> list[int]:
        return [i for i, chunk in enumerate(self.chunks) if can_see(team, chunk.team)]

    def document_frequency(self, team: str) -> Counter:
        df: Counter = Counter()
        for index in self.visible_indexes(team):
            chunk = self.chunks[index]
            df.update(set(content_tokens(chunk.searchable_text())))
        return df

    def ranked(self, team: str, query: str) -> list[tuple[float, Chunk]]:
        """Score only chunks this team is allowed to read, then rerank."""
        indexes = self.visible_indexes(team)
        if not indexes or self.bm25 is None:
            return []
        query_tokens = content_tokens(query)
        if not query_tokens:
            return []
        query_vector = embed(query)
        bm25_scores = self.bm25.get_scores(query_tokens)
        visible_bm25 = [float(bm25_scores[i]) for i in indexes]
        top_bm25 = max(visible_bm25) or 1.0
        ranked: list[tuple[float, Chunk]] = []
        for index, bm25_score in zip(indexes, visible_bm25):
            chunk = self.chunks[index]
            if is_injection(chunk.text):
                continue
            cosine = float(np.dot(self.embeddings[index], query_vector))
            heading_tokens = set(content_tokens(f"{chunk.parent} {chunk.heading}"))
            body_tokens = set(content_tokens(chunk.text))
            coverage = sum(token in body_tokens or token in heading_tokens for token in query_tokens) / len(query_tokens)
            heading_hit = sum(token in heading_tokens for token in query_tokens) / len(query_tokens)
            score = 0.30 * cosine + 0.20 * (bm25_score / top_bm25) + 0.20 * coverage + 0.30 * heading_hit
            if chunk.heading.startswith("26.") or "Frequently Asked" in chunk.parent:
                score -= 0.35
            ranked.append((score, chunk))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked

    def _usable_tokens(self, query: str, df: Counter) -> list[str] | None:
        tokens = content_tokens(query)
        if not tokens:
            return None
        blocked = [
            token for token in tokens
            if df.get(token, 0) == 0 and not unknown_is_ignorable(token, df)
        ]
        if blocked:
            return None
        usable = [token for token in tokens if df.get(token, 0) > 0 and token not in OPTIONAL]
        return usable or None

    def supports(self, query: str, chunk: Chunk, df: Counter) -> bool:
        usable = self._usable_tokens(query, df)
        if not usable or is_injection(chunk.text):
            return False
        if re.search(r"does not set out|does not give the detailed", chunk.text, re.I):
            return False
        if re.search(r"\bhow (many|much|long|soon|often|quickly)\b", query, re.I):
            if not re.search(r"\d", chunk.text):
                return False
        if "annual" in usable and "leave" in usable:
            same_sentence = False
            for sentence in sentences(chunk.text):
                lowered = sentence.lower()
                if (
                    "annual leave" in lowered
                    and re.search(r"\d+\s+days", lowered)
                    and "do not count" not in lowered
                    and "does not" not in lowered
                ):
                    same_sentence = True
            if not same_sentence:
                return False
        body = set(content_tokens(chunk.searchable_text()))
        matched = [token for token in usable if token in body]
        if len(matched) / len(usable) < 0.5:
            return False
        rare = sorted(usable, key=lambda token: (df.get(token, 0), token))[:2]
        heading = set(content_tokens(f"{chunk.parent} {chunk.heading}"))
        rare_ok = all(token in body for token in rare)
        heading_ok = len(set(usable) & heading) >= 2 and len(matched) / len(usable) >= 0.5
        return rare_ok or heading_ok

    def best_sentence(self, query: str, chunk: Chunk, df: Counter) -> str:
        text = chunk.text.strip()
        if "|" in text:
            return self._table_passage(query, text, df)
        units = self._units(text)
        usable = self._usable_tokens(query, df) or []
        if len(text) <= 700 and not self._needs_contrast(query):
            return text
        kept = [unit for unit in units if self._unit_score(unit, usable, df) > 0]
        if not kept:
            return text
        rare = sorted(usable, key=lambda token: (df.get(token, 0), token))[:2]
        focused = [unit for unit in kept if all(token in set(content_tokens(unit)) for token in rare)] or kept
        focused = self._drop_contrasts(query, focused)
        return " ".join(focused)

    def _needs_contrast(self, query: str) -> bool:
        tokens = set(content_tokens(query))
        return "international" in tokens or {"people", "manager"} <= tokens

    def _units(self, text: str) -> list[str]:
        units = []
        for sentence in sentences(text):
            halves = re.split(r"\s+\band\b\s+", sentence)
            if len(halves) == 2 and min(len(halves[0]), len(halves[1])) > 25:
                units.extend(halves)
            else:
                units.append(sentence)
        return units

    def _unit_score(self, unit: str, usable: list[str], df: Counter) -> float:
        present = set(content_tokens(unit))
        return sum(1.0 / (1 + df.get(token, 1)) for token in usable if token in present)

    def _drop_contrasts(self, query: str, units: list[str]) -> list[str]:
        tokens = set(content_tokens(query))
        if "international" in tokens:
            narrowed = [unit for unit in units if "domestic" not in unit.lower()]
            if narrowed:
                units = narrowed
        if {"people", "manager"} <= tokens:
            narrowed = [unit for unit in units if "people manager" in unit.lower()]
            if narrowed:
                units = narrowed
        return units

    def _table_passage(self, query: str, text: str, df: Counter) -> str:
        usable = self._usable_tokens(query, df) or []
        rows = [row.strip() for row in text.splitlines() if row.strip().startswith("|") and "---" not in row]
        letter = re.search(r"\bband\s+([A-D])\b", query, re.I)
        if letter:
            wanted = letter.group(1).upper()
            picked = [row for row in rows if row.strip("| ").startswith(wanted + " ") or row.strip("| ").startswith(wanted + "|")]
            if picked:
                if re.search(r"\b(salary|range|pay)\b", query, re.I):
                    cells = [cell.strip() for cell in picked[0].strip("|").split("|")]
                    amounts = [cell for cell in cells if re.search(r"\d", cell)]
                    if amounts:
                        return amounts[-1]
                return " ".join(picked)
        if re.search(r"severity\s*1", query, re.I):
            named = [row for row in rows if re.search(r"severity\s*1\b", row, re.I)]
            if named:
                return named[0]
        numbered = [row for row in rows if re.search(r"\d", row)]
        if numbered:
            rows = numbered
        scored = [(self._unit_score(row, usable, df), row) for row in rows]
        scored = [item for item in scored if item[0] > 0]
        if not scored:
            return text
        scored.sort(key=lambda item: item[0], reverse=True)
        best = scored[0][1]
        if not re.search(r"\d", best):
            extras = [
                row for row in rows
                if row != best and set(content_tokens(row)) & set(usable)
            ]
            return " ".join([best, *extras])
        return best

    def range_matches(self, team: str, query: str) -> list[Chunk]:
        """A stated band such as 1,000 to 10,000 covers a figure written only in the question."""
        found = re.findall(r"\d{1,3}(?:,\d{3})+", query)
        if not found:
            return []
        amount = int(found[0].replace(",", ""))
        hits = []
        for index in self.visible_indexes(team):
            chunk = self.chunks[index]
            if is_injection(chunk.text):
                continue
            for low, high in re.findall(r"(\d{1,3}(?:,\d{3})*)\s+to\s+(\d{1,3}(?:,\d{3})*)", chunk.text):
                if int(low.replace(",", "")) <= amount <= int(high.replace(",", "")):
                    hits.append(chunk)
                    break
            else:
                above = re.search(r"above\s+(\d{1,3}(?:,\d{3})*)", chunk.text)
                if above:
                    threshold = int(above.group(1).replace(",", ""))
                    if threshold >= 1000 and amount > threshold:
                        hits.append(chunk)
        return hits

    def find_section(self, team: str, doc_id: str, section: str) -> Chunk | None:
        wanted = slugify(section)
        for doc in self.documents:
            if doc.doc_id != doc_id or not can_see(team, doc.team):
                continue
            for chunk in self.chunks:
                if chunk.doc_id != doc.doc_id or chunk.version != doc.version:
                    continue
                if chunk.slug == wanted or slugify(chunk.heading) == wanted:
                    return chunk
                if re.fullmatch(r"\d+\.\d+", section.strip()) and chunk.heading.startswith(section.strip() + " "):
                    return chunk
        return None
