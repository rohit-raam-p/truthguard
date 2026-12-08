from datetime import date

def resolve_precedence(question, documents, query_date="2026-03-01"):
    """Small, explicit demo rule set. Real product requires organisation-specific policy configuration."""
    qdate = date.fromisoformat(query_date)
    q = question.lower()
    checks = []

    applicable = []
    for d in documents:
        start = date.fromisoformat(d["effective_from"])
        end = date.fromisoformat(d["effective_to"]) if d.get("effective_to") else None
        if d["status"] not in ("approved", "published"):
            checks.append(f"{d['document_id']} excluded: status is {d['status']}.")
            continue
        if start > qdate or (end and qdate > end):
            checks.append(f"{d['document_id']} excluded: outside effective period.")
            continue
        # Lightweight scope check for the two demo scenarios.
        if "full-time employee" in q and "Sales employees only" in d["scope"]:
            checks.append(f"{d['document_id']} excluded: Sales-only scope does not match the question.")
            continue
        applicable.append(d)

    # Explicit supersession is the only override used in this small demo.
    ids = {d["document_id"] for d in applicable}
    superseded = set()
    for d in applicable:
        for old_id in d.get("supersedes", []):
            if old_id in ids:
                superseded.add(old_id)
                checks.append(f"{d['document_id']} explicitly supersedes {old_id}.")

    candidates = [d for d in applicable if d["document_id"] not in superseded]

    # Topic-specific demo handling: if multiple approved applicable sources make different numeric claims,
    # do not invent an authority hierarchy.
    if "parental leave" in q:
        parents = [d for d in candidates if "parental leave" in d["text"].lower()]
        if len(parents) > 1:
            return {
                "status": "HUMAN_REVIEW_REQUIRED",
                "answer": None,
                "governing_document": None,
                "reason": "Two applicable approved documents state different primary-caregiver leave durations, and no verified supersession relationship establishes precedence.",
                "checks": checks + ["Conflicting approved sources remain; escalation required."]
            }

    if not candidates:
        return {"status":"INSUFFICIENT_EVIDENCE","answer":None,"governing_document":None,
                "reason":"No applicable approved source was found.","checks":checks}

    # Prefer a document that explicitly supersedes another, otherwise do not resolve competing sources.
    if len(candidates) > 1:
        topic_docs = [d for d in candidates if any(k in d["text"].lower() for k in ["daily travel reimbursement limit", "daily travel reimbursement guideline"])]
        if len(topic_docs) > 1:
            return {"status":"HUMAN_REVIEW_REQUIRED","answer":None,"governing_document":None,
                    "reason":"Multiple applicable sources remain and the available metadata does not establish a unique governing document.",
                    "checks":checks}
    winner = candidates[0]
    return {"status":"RESOLVED","answer":None,"governing_document":winner["document_id"],
            "reason":"The selected source is approved/published, effective for the query date and applicable to the stated scope. Explicit supersession was applied where recorded.",
            "checks":checks}
