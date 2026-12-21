MAX_REVISIONS = 3


def process_human_review(
    state: dict,
    review: dict,
) -> dict:
    approved = bool(review.get("approved", False))
    revision_count = int(state.get("revision_count", 0))

    if not approved:
        revision_count = min(MAX_REVISIONS, revision_count + 1)

    return {
        "approved": approved,
        "human_feedback": str(review.get("feedback", "")).strip(),
        "revision_count": revision_count,
    }


def route_human_review(state: dict) -> str:
    if state.get("approved", False):
        return "final_agent"

    if int(state.get("revision_count", 0) or 0) >= MAX_REVISIONS:
        return "revision_limit"

    return "revise"


def route_revision_limit(state: dict) -> str:
    return "final_agent" if state.get("approved", False) else "discard_agent"


def approved_draft(draft: str) -> str:
    """Approval returns the reviewed draft without any rewriting."""
    return draft
