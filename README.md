# TruthGuard — VS Code Presentation Prototype

A small, structured prototype for demonstrating evidence-aware conflict resolution over synthetic HR policies.

## Important scope note

This is a presentation prototype, not the complete TruthGuard architecture. The current demo loads a small in-memory synthetic corpus so the UI can run without database setup. `database/schema.sql` records the intended PostgreSQL + pgvector schema for the next integration step. Do not claim PostgreSQL is currently powering retrieval until the database adapter is implemented and connected.

## 1. Setup in Windows PowerShell

Use Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

Editable installation makes the `src/truthguard` package importable without modifying `sys.path`.

Run the app:

```powershell
python -m streamlit run app.py
```

The first run may download model weights and require internet access. If model downloads fail, the prototype has a keyword/numeric fallback for the presentation. Clearly identify fallback mode in the UI.

## 2. Suggested demo sequence

Choose an example from the categorized question list or switch to **Custom question**. Both use the same pipeline against the six synthetic HR documents.

1. Ask: "What is the daily travel reimbursement limit for a full-time employee?"
2. Show HR-001 ($50), HR-002 ($75), HR-003 ($100, Sales-only) and HR-004 ($90, draft).
3. Explain why HR-002 is selected: approved, effective, explicitly supersedes HR-001, and the Sales FAQ is out of scope.
4. Ask: "How many weeks of paid parental leave do eligible primary caregivers receive?"
5. Show that HR-012 and HR-013 are both approved and applicable but conflict without recorded supersession. TruthGuard requires human review.
6. Try an unsupported custom question. The prototype returns no answer when it cannot establish a unique applicable source; it may require human review because retrieval can return broadly related synthetic documents.

## 3. Architecture represented

- `src/truthguard/retrieval/`: semantic retrieval with a keyword fallback.
- `src/truthguard/verification/`: NLI conflict verification with separate numeric discrepancy checks.
- `src/truthguard/precedence/`: deterministic, explicit demo rules.
- `src/truthguard/pipeline.py`: coordinates retrieval, verification and resolution.
- `src/truthguard/demo_data.py`: synthetic demo corpus and example questions.
- `app.py`: Streamlit interface.
- `database/schema.sql`: placeholder for the planned PostgreSQL + pgvector schema.

## 4. Known limitations — be transparent

- The current corpus is in Python, not loaded from PostgreSQL.
- The retrieval path returns a fixed number of top-ranked documents; the small demo corpus may include evidence unrelated to a custom question.
- NLI confidence is a model prediction, not factual certainty. Long, multi-topic documents need better segmentation and evidence-level validation.
- Scope handling and answer extraction are deliberately narrow and demo-specific.
- The prototype is not production-ready and does not implement enterprise authentication or document-level permissions.
