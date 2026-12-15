# BimaSentinel

BimaSentinel is an AI-assisted motor insurance claims investigation prototype for Kenya, with traceable risk findings and a human review workflow.

## What it does

- Looks up a sample customer and their policy, then accepts a claim with supporting documents and damage photos, as images or PDFs.
- Runs seven AI investigators covering the vehicle, policy, customer history, documents, police report, damage, and fraud indicators. Each one calls lookup and verification tools, and damage and fraud checks use the vehicle valuation.
- Reads PDF attachments. The document investigator reads the text of each page and cites page numbers. Scanned PDFs without a text layer have their first three pages sent to the vision model.
- Records where each piece of evidence came from: the check, the tool, the record or file and page, and whether it was checked, missing, in conflict, or unavailable. The case view groups evidence by check.
- Routes each claim to standard or manual review. Claims with missing evidence, or with any high-risk check, go to manual review. The system never settles a claim.
- Gives claims officers a queue and a case view for reviewing evidence and recording a decision. Decisions need the reviewer’s name. Rejections, approvals of manual-review claims, and claims with unknown, high or critical risk also need notes of at least 20 characters. Each completed investigation and decision is kept in an audit trail shown on the case.
- Sends optional SMS notifications through the Africa’s Talking sandbox.

The React, Vite, and Tailwind frontend talks to a FastAPI backend. LangGraph coordinates the investigation, and SQLite stores claim records, decisions, and the audit trail. Use synthetic claims and attachments for local demonstrations.

Registry lookups (vehicle, policy, police, and fraud records) use bundled synthetic data behind repository classes. Live access to NTSA, police, and IMIDS records needs authorization that the project does not have. Until it does, results describe the bundled records, not live registries.

The [production-readiness review](docs/production-readiness.md) covers the agent audit, comparable claims systems, and the proposed insurer pilot.

## Run locally

Use Python 3.12 or later, [uv](https://docs.astral.sh/uv/), and Node.js 20.19 or later in the 20.x series, or Node.js 22.12 or later.

From the repository root, install the dependencies and create a local configuration file.

```bash
uv sync --locked
cp -n .env.examples .env
npm --prefix frontend ci
```

The dashboard and sample customer lookup work without AI credentials. To run a live investigation, set `GOOGLE_API_KEY` or `GROQ_API_KEY` in `.env`. Image analysis uses Groq. To enable sandbox SMS, set `AT_API_KEY` and `AT_USERNAME`.

**Terminal 1 · Backend**

```bash
uv run --no-sync python -m uvicorn backend.main:app --port 8000
```

**Terminal 2 · Frontend**

```bash
npm --prefix frontend run dev -- --host 127.0.0.1
```

Open the [claim form](http://127.0.0.1:5173/) and look up `CUS-001`. Use the [claims queue](http://127.0.0.1:5173/dashboard) to follow the investigation and record a decision. The [API docs](http://127.0.0.1:8000/docs) list the available endpoints.

Use **Stop investigation** on a running claim to end that run. You can retry the saved claim and attachments. Each run has a five-minute deadline and a shared budget of 60 text and image model attempts. Set `BIMA_MAX_MODEL_ATTEMPTS` in `.env` to adjust the budget. Agents also exit the tool loop when a response asks only for checks they already ran.

If port `8000` is occupied, start the backend with `--port 8001` and run `BIMA_API_TARGET=http://127.0.0.1:8001 npm --prefix frontend run dev -- --host 127.0.0.1`. Run one backend process per database when trying the investigation workflow.

## Check changes

```bash
export GROQ_API_KEY= GOOGLE_API_KEY= AT_API_KEY= AT_USERNAME=
uv run --no-sync python -m unittest discover -s backend/tests -v
uv run --no-sync python graph/notebooks/test_e2e.py
PYTHONPATH=. uv run --no-sync python graph/notebooks/test_deterministic.py
npm --prefix frontend run lint
npm --prefix frontend run build
```

These checks run without live model or SMS credentials.

## Evaluate routing

```bash
uv run --no-sync python eval/run.py
```

The evaluation runs each synthetic scenario in `eval/scenarios/` through the full investigation, offline. Each scenario covers a case such as a routine claim, a loss outside the policy term, a police report mismatch, missing documents, a stale repair quote, a claim above the vehicle value, three high-risk checks, or an unavailable source. The agents follow a scripted tool plan instead of calling a model, so the run needs no credentials and gives the same result each time.

The command prints expected and actual routing for each case and writes `eval/out/<git-sha>.json`. The file records the code version and hashes of the mock data and rule files. It also includes the routing for each case, a confusion matrix, and the share of evidence that names its source. The command exits with an error if any case is misrouted. A unit test also fails if any incomplete scenario reaches standard review.

## Explore the architecture

- [Investigation workflow](docs/investigation-workflow.md) shows the execution order from the compiled LangGraph workflow.
- [Graphify report](graphify-out/GRAPH_REPORT.md) and [interactive graph](graphify-out/graph.html) show code dependencies. Open the HTML file in a browser from your local clone.

Refresh both maps after changing the workflow or its supporting code. The refresh reads project code and compiles the workflow without running an investigation.

```bash
bash scripts/update-architecture.sh
GRAPHIFY_NO_AUTO_REFRESH=1 uv tool run --from graphifyy==0.9.129 graphify explain run_damage
```
