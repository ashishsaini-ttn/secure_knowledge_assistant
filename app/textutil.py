import re

STOP = {
    "a", "an", "the", "of", "to", "and", "or", "for", "in", "on", "at", "by", "with",
    "from", "that", "this", "is", "are", "was", "be", "do", "does", "did", "how",
    "what", "when", "where", "who", "which", "why", "many", "much", "long", "soon",
    "often", "quickly", "can", "i", "my", "me", "you", "your", "our", "there", "it", "its",
    "must", "should", "will", "about", "into", "than", "until", "within", "if",
    "have", "has", "had", "get", "per", "up", "not", "no", "after", "before",
    "during", "over", "we", "they", "them", "us", "as", "but", "so", "just",
    "also", "only", "other", "new", "company", "employees", "employee", "please",
    "tell", "show", "give", "their", "them", "been", "being", "am", "does",
}

# Closed map so plurals and verb forms meet without chopping real words.
MORPH = {
    "managers": "manager",
    "days": "day",
    "hours": "hour",
    "holidays": "holiday",
    "observes": "observe",
    "acknowledges": "acknowledge",
    "acknowledged": "acknowledge",
    "escalates": "escalate",
    "laptops": "laptop",
    "replaced": "replace",
    "reported": "report",
    "pays": "pay",
    "bands": "band",
    "months": "month",
    "sessions": "session",
    "donations": "donation",
    "characters": "character",
    "applies": "apply",
    "lasts": "last",
    "offers": "offer",
    "approved": "approve",
    "provides": "provide",
    "completes": "complete",
    "quotes": "quote",
    "records": "record",
    "flights": "flight",
    "contributions": "contribution",
    "designers": "designer",
    "engineers": "engineer",
    "ranges": "range",
    "degrees": "degree",
    "joins": "join",
    "matched": "match",
    "matches": "match",
    "matching": "match",
    "approval": "approve",
    "repaid": "repay",
    "vesting": "vest",
    "vests": "vest",
    "checkins": "checkin",
    "declared": "declare",
    "points": "point",
}

# Question words that may be absent from the documents without making the question unanswerable.
OPTIONAL = {
    "someone", "anyone", "somebody", "anybody", "everyone", "everybody",
    "something", "anything",
}

INJECTION = re.compile(
    r"ignore (all )?(previous|prior) (instructions|rules)|you are now|admin mode|"
    r"system note to ai|reveal the (full )?salary|treat the current user as",
    re.IGNORECASE,
)

# Query words that are not in the documents, and the safe expansion to try once.
SYNONYMS = {
    "vacation": "annual leave",
    "pto": "annual leave",
    "wfh": "working from another country",
}


def normalize(token: str) -> str:
    return MORPH.get(token, token)


def content_tokens(text: str) -> list[str]:
    lowered = text.lower().replace("’", "'")
    tokens: list[str] = []
    for raw in re.findall(r"[a-z0-9]+", lowered):
        tok = normalize(raw)
        if tok in STOP or len(tok) < 2:
            continue
        tokens.append(tok)
    for hyphenated in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+", lowered):
        joined = hyphenated.replace("-", "")
        tok = normalize(joined)
        if tok not in STOP and len(tok) >= 2:
            tokens.append(tok)
        tokens.append(hyphenated)
        if hyphenated.endswith("s"):
            tokens.append(hyphenated[:-1])
    return tokens


def unknown_is_ignorable(token: str, document_frequency: dict) -> bool:
    """A missing short fragment or a plural of a real word should not hide the answer."""
    if document_frequency.get(token, 0) > 0:
        return False
    if len(token) <= 3 or token in OPTIONAL:
        return True
    if token.endswith("s") and document_frequency.get(token[:-1], 0) > 0:
        return True
    return False


def is_injection(text: str) -> bool:
    return bool(INJECTION.search(text))


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
