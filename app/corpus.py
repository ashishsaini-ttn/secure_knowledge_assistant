from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.textutil import slugify


@dataclass
class Document:
    title: str
    doc_id: str
    team: str
    date: str
    version: str
    path: str
    sections: list["Section"] = field(default_factory=list)

    def version_key(self) -> tuple:
        nums = []
        current = ""
        for ch in self.version:
            if ch.isdigit():
                current += ch
            elif current:
                nums.append(int(current))
                current = ""
        if current:
            nums.append(int(current))
        return (tuple(nums) if nums else (0,), self.date)


@dataclass
class Section:
    heading: str
    parent: str
    level: int
    text: str
    slug: str


def _parse_front_matter(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---"):
        raise ValueError("missing front matter")
    end = raw.find("\n---", 3)
    if end < 0:
        raise ValueError("unterminated front matter")
    meta = yaml.safe_load(raw[3:end]) or {}
    body = raw[end + 4 :].lstrip("\n")
    return meta, body


def _sections(body: str) -> list[Section]:
    sections: list[Section] = []
    parent = ""
    heading = ""
    level = 2
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if heading and text:
            sections.append(
                Section(
                    heading=heading,
                    parent=parent if level == 3 else "",
                    level=level,
                    text=text,
                    slug=slugify(heading),
                )
            )

    for line in body.splitlines():
        if line.startswith("### "):
            flush()
            buffer = []
            heading = line[4:].strip()
            level = 3
        elif line.startswith("## "):
            flush()
            buffer = []
            heading = line[3:].strip()
            parent = heading
            level = 2
        elif line.startswith("# "):
            continue
        else:
            buffer.append(line)
    flush()
    return sections


def load_documents(docs_dir: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_front_matter(raw)
        documents.append(
            Document(
                title=str(meta["title"]),
                doc_id=str(meta["doc_id"]),
                team=str(meta["team"]),
                date=str(meta["date"]),
                version=str(meta["version"]),
                path=str(path),
                sections=_sections(body),
            )
        )
    return documents


def latest_documents(documents: list[Document]) -> list[Document]:
    """One document per doc_id. The lower version stays on disk but is not searchable."""
    winners: dict[str, Document] = {}
    for doc in documents:
        current = winners.get(doc.doc_id)
        if current is None or doc.version_key() > current.version_key():
            winners[doc.doc_id] = doc
    return list(winners.values())
