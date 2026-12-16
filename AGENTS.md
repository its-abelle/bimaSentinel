# BimaSentinel — Agent Guide

## Project
Motor insurance claims investigation platform powered by a LangGraph agent pipeline.
Stacks: LangGraph (Python) → FastAPI → React + Vite + Tailwind.

## Architecture

```
Frontend (React/Vite)  →  FastAPI (backend/)  →  LangGraph (graph/)
       │                        │                        │
       │  SSE stream            │  POST /investigate     │  astream_events
       └────────────────────────┴────────────────────────┘
```

- **graph/**: seven LLM tool-calling domain agents (vehicle, policy, customer, document, police, damage, fraud) plus rule-based risk assessment, review routing and a communication step, wired in `graph/main.py` as a single `compiled_main` orchestrator
- **backend/**: FastAPI with async SQLAlchemy (SQLite), SSE streaming service, file upload, dashboard and audit-trail endpoints
- **frontend/**: React 19 + TypeScript + Tailwind v4, a Login page and 3 signed-in pages (SubmitClaim, Investigation, Dashboard)
- **eval/**: offline routing and required-evidence evaluation over synthetic scenarios

## How to run

Run these from the repository root.

```bash
uv sync --locked
npm --prefix frontend ci

# Backend (Terminal 1); the BIMA_* variables are for a plain-HTTP laptop demo only
BIMA_ENV=local BIMA_DEMO_ACCOUNTS=1 BIMA_COOKIE_SECURE=0 \
  uv run --no-sync python -m uvicorn backend.main:app --port 8000

# Frontend (Terminal 2)
npm --prefix frontend run dev -- --host 127.0.0.1
```

Frontend dev server proxies `/api` to `localhost:8000` (same origin, so the session cookie is sent).

Sign in at `/login`. With `BIMA_ENV=local` and `BIMA_DEMO_ACCOUNTS=1` (both required) the demo officers are `demo.officer` / `demo-officer-pass` and `demo.admin` / `demo-admin-pass`; `BIMA_COOKIE_SECURE=0` lets the browser keep the session cookie over plain HTTP. `BIMA_ENV` defaults to `production`: no demo accounts and Secure cookies. Configure officers with `BIMA_OFFICER_*` / `BIMA_ADMIN_*` (`_USERNAME`, `_PASSWORD`, `_DISPLAY_NAME`); see `.env.examples`. Startup disables any officer not in the current configuration and revokes its sessions.

## Key files

| File | Purpose |
|---|---|
| `graph/main.py` | Main orchestrator — vehicle, policy, customer, document and police start together; damage and fraud wait for the vehicle valuation; all seven fan in to risk → recommendation → communication |
| `graph/sub_graphs/*.py` | Agent sub-graphs: prompt, tool loop, and `parse_output`, which turns matched tool results into findings and evidence |
| `graph/evidence.py` | Claim-linked evidence checks and provenance (`domain`, `source`, `ref`, `status`), anchored to the claim's records; a domain with gaps gets `missing` entries and becomes UNKNOWN unless it passes a known HIGH/CRITICAL `known_level` |
| `graph/pdf.py` | PDF text extraction (pypdf, page count verified by walking the page tree, not `/Count`) and rendering (pypdfium2, chosen pages, at most 3); `extract_attachment` tracks coverage per page, renders textless pages of mixed PDFs and reports `pages_missing` in a one-at-a-time worker process: 20 s, 512 MB, 10 MB, 30 pages, 4,000 chars/page, 20,000 chars total; failures return `status` `unavailable`/`too_large` |
| `graph/document/tools.py` | Attachment tools; a tool-free extraction call returns only `DocumentExtraction` fields (strict pydantic schema), never raw text. The extraction is bound to the attachment's registered type, the model's free-text `reason` is dropped for a fixed-vocabulary `audit`, and a name or number with characters such a field cannot hold is blanked and listed in `rejected_fields`. `check_document_expiry` takes the attachment's `file_path` |
| `graph/sub_graphs/document_intelligence.py` | Per-attachment gate: a reading as the registered type, required fields per type (`REQUIRED_EXTRACTION_FIELDS`), a format result for the exact extracted number, code-side name/number/date checks, an expiry result keyed by attachment path, page coverage, duplicate conflicts. Format flags and their provenance come from the exact results for the known numbers |
| `graph/vision.py` | Groq vision calls for images and rendered PDF pages, limited to the claim's registered attachments |
| `graph/investigation_limits.py` | Shared model-attempt budget, cancellation, tool-round limit, and the registered-attachment check and type registry. With no active investigation, attachment reads fail closed unless `BIMA_ALLOW_UNREGISTERED_ATTACHMENTS=1` (notebooks and developer tools only) |
| `graph/aggregator/risk.py` | Rule-based risk aggregation (weighted average, CRITICAL override, 3+ HIGH escalation, UNKNOWN when any check lacks evidence unless a known CRITICAL stands); breakdown entries carry `complete` |
| `graph/recommendation/risk.py` | Review routing: `STANDARD_REVIEW` only when overall risk is LOW and no check is HIGH or CRITICAL; everything else is `MANUAL_REVIEW`. Settlement is always 0; an officer decides |
| `backend/services/agent_service.py` | `run_investigation()` — invokes `compiled_main.astream_events()`, yields SSE, persists results and the `investigation_completed` event |
| `backend/csrf.py` | Rejects unsafe-method requests whose `Origin`/`Referer` is neither in `BIMA_FRONTEND_ORIGIN` nor the API's own origin (Vite proxy requests are same-origin) |
| `backend/auth.py`, `backend/routers/auth.py` | Officer login/logout/me, scrypt hashes (at most 2 at once), in-memory login throttle (5 failures per username, 20 per address, 15 min), hashed server-side sessions rejected when the officer is missing or disabled, SSE streams re-checked every heartbeat, `current_officer` dependency on every claims/documents/dashboard/customer route |
| `backend/routers/dashboard.py` | Officer decisions: reviewer is the signed-in officer; body carries the reviewed `investigation_id` (409 if stale, if the status changed, or if no `investigation_completed` event was saved for that run); notes of 20+ characters for REJECT, CONDITIONAL, APPROVE on MANUAL_REVIEW, or UNKNOWN/HIGH/CRITICAL risk; replay only for the same officer, decision, notes and investigation; a lost concurrent race returns that replay or 409 |
| `backend/services/snapshots.py` | Saved-result checks: a decidable claim with no snapshot for its current run (e.g. completed before runs had ids) has `needs_rerun` and can be investigated again through `POST /investigate`, which records `investigation_rerun` |
| `backend/routers/claims.py` | Claims API, including `GET /api/claims/{id}/events` (audit trail) |
| `backend/db/models.py` | ORM: `Claim`, `Document`, `ClaimEvent`, `Officer`, `OfficerSession` |
| `frontend/src/hooks/useSSE.ts` | React hook that maps SSE events to node progress |
| `frontend/src/pages/Investigation.tsx` | Case view: progress, domain results, evidence grouped by domain with source and reference |
| `frontend/src/components/investigation/RecommendationCard.tsx` | Routing, decision form and audit-trail timeline |
| `eval/run.py` | Offline evaluation with real PDF fixtures and fake providers; asserts routing and each scenario's `required_evidence`; writes `eval/out/<git-sha>.json` |

## Design decisions

- **SSE over WebSocket** — one-directional stream from agent to frontend; no need for bidirectional
- **SQLite** — zero-config, swap to PostgreSQL by changing `DATABASE_URL` in config. `init_db()` upgrades older databases on startup (new tables and columns)
- **LLM agents, rule-based scoring** — the seven domain agents choose and call their tools with an LLM; risk scores come from the recorded tool results, and aggregation and routing are rule-based so results are predictable
- **Evidence before risk** — a domain without claim-linked tool evidence is UNKNOWN, which routes the claim to manual review
- **Attachments are data** — attachment text and images go only to a tool-free extraction call; the investigating agent sees validated fields, and the code re-checks names, numbers and dates against the claim
- **Authenticated officers** — every claim route needs a session cookie; the audit actor comes from the session, never the request body
- **Human decision** — the system never approves or rejects; it routes the claim and an officer records the decision
- **Registries are fixtures** — vehicle, policy, police and fraud lookups read `graph/mock-data/` through repository classes. Live NTSA, police and IMIDS access needs authorization that does not exist yet

## LLM config

Keys in `.env`:
```
GOOGLE_API_KEY=...
GROQ_API_KEY=...
```

`invoke_with_fallback()` in `graph/llm.py` tries up to three models. Agents start with Gemini and fall back to Groq; set `BIMA_LLM_PREFERRED_PROVIDER=groq` to reverse that. Image and scanned-PDF analysis uses the Groq vision model in `graph/vision.py`.

## Notifications

SMS goes through the Africa's Talking sandbox (`backend/services/sms_service.py`) when `AT_API_KEY` is set: on claim receipt and when a decision is recorded. Email dispatch is still a TODO in `backend/services/agent_service.py`.

## Tests

Blank the credentials so nothing calls a live model or SMS gateway:

```bash
export GROQ_API_KEY= GOOGLE_API_KEY= AT_API_KEY= AT_USERNAME=
uv run --no-sync python -m unittest discover -s backend/tests -v
uv run --no-sync python graph/notebooks/test_e2e.py
PYTHONPATH=. uv run --no-sync python graph/notebooks/test_deterministic.py
uv run --no-sync python eval/run.py
npm --prefix frontend run lint
npm --prefix frontend run build
```

Compiled `__pycache__` files are tracked in this repository; set `PYTHONDONTWRITEBYTECODE=1` to keep them out of your diff.

## Build frontend for production

```bash
npm --prefix frontend run build
```
Output goes to `frontend/dist/`. Mount via FastAPI `StaticFiles` when ready to deploy as a single service.
