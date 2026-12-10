from app.config import API_KEYS


def team_from_key(api_key: str | None) -> str | None:
    """Return the team bound to this key.

    Missing, unknown, and revoked keys all fail the same way. The team never
    comes from the question text.
    """
    if not api_key:
        return None
    record = API_KEYS.get(api_key)
    if record is None or record["revoked"]:
        return None
    return record["team"]


def can_see(user_team: str, document_team: str) -> bool:
    if document_team == "all":
        return True
    return user_team == document_team
