DEMO_DOCUMENTS = [
    {
        "document_id": "HR-001",
        "title": "Travel Reimbursement Policy v1.0",
        "status": "approved",
        "scope": "All full-time employees",
        "effective_from": "2025-01-01",
        "effective_to": None,
        "supersedes": [],
        "text": "The daily travel reimbursement limit is $50 per eligible full-time employee. This policy applies to domestic business travel approved by the employee's manager."
    },
    {
        "document_id": "HR-002",
        "title": "Travel Reimbursement Amendment v2.0",
        "status": "approved",
        "scope": "All full-time employees",
        "effective_from": "2026-01-01",
        "effective_to": None,
        "supersedes": ["HR-001"],
        "text": "Effective 1 January 2026, the daily travel reimbursement limit is $75 per eligible full-time employee. This amendment supersedes the daily-limit provision in HR-001."
    },
    {
        "document_id": "HR-003",
        "title": "Sales Travel FAQ",
        "status": "published",
        "scope": "Sales employees only",
        "effective_from": "2025-06-01",
        "effective_to": None,
        "supersedes": [],
        "text": "For eligible Sales employees on approved travel, the daily travel reimbursement guideline is $100. This FAQ applies only to Sales employees and does not amend the company-wide Travel Reimbursement Policy."
    },
    {
        "document_id": "HR-004",
        "title": "Travel Reimbursement Draft v3.0",
        "status": "draft",
        "scope": "All full-time employees",
        "effective_from": "2026-07-01",
        "effective_to": None,
        "supersedes": [],
        "text": "Proposed daily travel reimbursement limit: $90. This document is a draft for consultation and is not approved or effective."
    },
    {
        "document_id": "HR-012",
        "title": "Parental Leave Policy",
        "status": "approved",
        "scope": "Full-time employees",
        "effective_from": "2025-01-01",
        "effective_to": None,
        "supersedes": [],
        "text": "Eligible primary caregivers receive 16 weeks of paid parental leave. Eligible secondary caregivers receive four weeks of paid parental leave."
    },
    {
        "document_id": "HR-013",
        "title": "Parental Leave Operations Circular",
        "status": "approved",
        "scope": "Full-time employees",
        "effective_from": "2025-01-01",
        "effective_to": None,
        "supersedes": [],
        "text": "Eligible primary caregivers receive 18 weeks of paid parental leave. This circular is marked approved, but no document-level supersession relationship or authority hierarchy is recorded."
    }
]

DEMO_QUESTIONS = [
    "What is the daily travel reimbursement limit for a full-time employee?",
    "Does the proposed $90 travel limit apply now?",
    "How many weeks of paid parental leave do eligible primary caregivers receive?"
]

DEMO_QUESTION_CATEGORIES = {
    "Travel and reimbursement": (
        DEMO_QUESTIONS[0],
        DEMO_QUESTIONS[1],
        "What are the conflicting daily travel reimbursement amounts?",
        "What daily reimbursement guideline is stated for Sales employees?",
    ),
    "Leave and employee benefits": (
        DEMO_QUESTIONS[2],
        "How many weeks of paid parental leave do secondary caregivers receive?",
    ),
    "Policy conflicts and supersession": (
        "How do the two parental leave documents differ on primary caregiver leave?",
        "Do the parental leave documents establish which primary caregiver duration governs?",
        "Which travel amendment supersedes HR-001?",
    ),
    "Approval, scope, and applicability": (
        "What approval is required for domestic business travel?",
        "Does the Sales travel FAQ amend the company-wide travel policy?",
        "Does the $90 travel draft have approved status?",
        "Does the travel policy cover independent contractors?",
    ),
}

for _category_questions in DEMO_QUESTION_CATEGORIES.values():
    for _question in _category_questions:
        if _question not in DEMO_QUESTIONS:
            DEMO_QUESTIONS.append(_question)
