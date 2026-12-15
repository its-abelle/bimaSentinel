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
- **frontend/**: React 19 + TypeScript + Tailwind v4, 3 pages (SubmitClaim, Investigation, Dashboard)
- **eval/**: offline routing evaluation over synthetic scenarios

## How to run

Run these from the repository root.

```bash
uv sync --locked
npm --prefix frontend ci

# Backend (Terminal 1)
uv run --no-sync python -m uvicorn backend.main:app --port 8000

# Frontend (Terminal 2)
npm --prefix frontend run dev -- --host 127.0.0.1
```

Frontend dev server proxies `/api` and `/uploads` to `localhost:8000`.

## Key files

| File | Purpose |
|---|---|
| `graph/main.py` | Main orchestrator — vehicle, policy, customer, document and police start together; damage and fraud wait for the vehicle valuation; all seven fan in to risk → recommendation → communication |
| `graph/sub_graphs/*.py` | Agent sub-graphs: prompt, tool loop, and `parse_output`, which turns matched tool results into findings and evidence |
| `graph/evidence.py` | Claim-linked evidence checks and provenance (`domain`, `source`, `ref`, `status`); a domain with gaps becomes UNKNOWN and gets `missing` entries appended |
| `graph/pdf.py` | PDF text extraction (pypdf) and page rendering for scanned PDFs (pypdfium2, first 3 pages) |
| `graph/vision.py` | Groq vision calls for images and rendered PDF pages, limited to the claim's registered attachments |
| `graph/investigation_limits.py` | Shared model-attempt budget, cancellation, tool-round limit and the registered-attachment check |
| `graph/aggregator/risk.py` | Rule-based risk aggregation (weighted average, CRITICAL override, 3+ HIGH escalation, UNKNOWN when any check lacks evidence) |
| `graph/recommendation/risk.py` | Review routing: `STANDARD_REVIEW` only when overall risk is LOW and no check is HIGH or CRITICAL; everything else is `MANUAL_REVIEW`. Settlement is always 0; an officer decides |
| `backend/services/agent_service.py` | `run_investigation()` — invokes `compiled_main.astream_events()`, yields SSE, persists results and the `investigation_completed` event |
| `backend/routers/dashboard.py` | Officer decisions: reviewer name required; notes of 20+ characters for REJECT, APPROVE on MANUAL_REVIEW, or UNKNOWN/HIGH/CRITICAL risk |
| `backend/routers/claims.py` | Claims API, including `GET /api/claims/{id}/events` (audit trail) |
| `backend/db/models.py` | ORM: `Claim`, `Document`, `ClaimEvent` |
| `frontend/src/hooks/useSSE.ts` | React hook that maps SSE events to node progress |
| `frontend/src/pages/Investigation.tsx` | Case view: progress, domain results, evidence grouped by domain with source and reference |
| `frontend/src/components/investigation/RecommendationCard.tsx` | Routing, decision form and audit-trail timeline |
| `eval/run.py` | Offline evaluation; writes `eval/out/<git-sha>.json` |

## Design decisions

- **SSE over WebSocket** — one-directional stream from agent to frontend; no need for bidirectional
- **SQLite** — zero-config, swap to PostgreSQL by changing `DATABASE_URL` in config. `init_db()` upgrades older databases on startup (new tables and columns)
- **LLM agents, rule-based scoring** — the seven domain agents choose and call their tools with an LLM; risk scores come from the recorded tool results, and aggregation and routing are rule-based so results are predictable
- **Evidence before risk** — a domain without claim-linked tool evidence is UNKNOWN, which routes the claim to manual review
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
