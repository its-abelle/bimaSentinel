# BimaSentinel

BimaSentinel is an AI-assisted motor insurance claims investigation prototype for Kenya, with traceable risk findings and a human review workflow.

## What it does

- Looks up a sample customer and their policy, then accepts a claim with supporting documents and damage photos, as images or PDFs.
- Runs seven AI investigators covering the vehicle, policy, customer history, documents, police report, damage, and fraud indicators. Each one calls lookup and verification tools, and damage and fraud checks use the vehicle valuation.
- Reads PDF attachments in a separate, resource-limited process. A separate extraction step with no tools reads each attachment and returns only checked fields: name, number, date, flags and page numbers. The investigator never sees the raw document text. Scanned PDFs without a text layer have their first three pages sent to the vision model.
- Records where each piece of evidence came from: the check, the tool, the record or file and page, and whether it was checked, missing, in conflict, or unavailable. The case view groups evidence by check.
- Routes each claim to standard or manual review. Claims with missing evidence, or with any high-risk check, go to manual review. Every document attachment needs its own complete reading. A name the code cannot match to the claimant, a missing expiry check, a partly read PDF, or two conflicting attachments of one type each count as missing evidence. A known high or critical result stays visible even when other evidence is missing. The system never settles a claim.
- Requires officers to sign in. Every claim, document, audit and decision endpoint needs a session. The signed-in officer is recorded as the reviewer.
- Gives claims officers a queue and a case view for reviewing evidence and recording a decision. A decision applies only to the investigation the officer reviewed. If the claim has been re-investigated or has changed since, it is refused. Rejections, conditional approvals (the notes state the conditions), approvals of manual-review claims, and claims with unknown, high or critical risk need notes of at least 20 characters. Each completed investigation, with its findings, evidence and attachment references, and each decision is kept in an audit trail shown on the case.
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
BIMA_ENV=local BIMA_DEMO_ACCOUNTS=1 BIMA_COOKIE_SECURE=0 \
  uv run --no-sync python -m uvicorn backend.main:app --port 8000
```

These three variables are for a laptop demo over plain HTTP only. `BIMA_ENV=local` and `BIMA_DEMO_ACCOUNTS=1` together create the demo officers below, and `BIMA_COOKIE_SECURE=0` lets the browser keep the session cookie on `http://127.0.0.1:5173`. Without them the backend starts in production mode: no demo accounts and Secure cookies.

**Terminal 2 · Frontend**

```bash
npm --prefix frontend run dev -- --host 127.0.0.1
```

Open the [sign-in page](http://127.0.0.1:5173/login) and sign in. Then open the [claim form](http://127.0.0.1:5173/) and look up `CUS-001`. Use the [claims queue](http://127.0.0.1:5173/dashboard) to follow the investigation and record a decision. The [API docs](http://127.0.0.1:8000/docs) list the available endpoints.

Use **Stop investigation** on a running claim to end that run. You can retry the saved claim and attachments. Each run has a five-minute deadline and a shared budget of 60 text and image model attempts. Set `BIMA_MAX_MODEL_ATTEMPTS` in `.env` to adjust the budget. Agents also exit the tool loop when a response asks only for checks they already ran.

### Officer sign-in

With `BIMA_ENV=local` and `BIMA_DEMO_ACCOUNTS=1` both set, the backend creates two synthetic demo officers for any role whose credentials are not set:

| Username | Password | Role |
|---|---|---|
| `demo.officer` | `demo-officer-pass` | officer |
| `demo.admin` | `demo-admin-pass` | admin |

These accounts exist only for local demonstrations. `BIMA_ENV` defaults to `production`, where `BIMA_DEMO_ACCOUNTS` is ignored. Configure real officers with `BIMA_OFFICER_USERNAME`, `BIMA_OFFICER_PASSWORD` and `BIMA_OFFICER_DISPLAY_NAME`, and `BIMA_ADMIN_USERNAME`, `BIMA_ADMIN_PASSWORD` and `BIMA_ADMIN_DISPLAY_NAME`. On startup the officer table is made to match the configuration. A changed password is updated and that officer's sessions end. Any officer that is no longer configured, such as a demo account left in a database from a local run, is disabled and its sessions are revoked. A session whose officer is missing or disabled is rejected.

Passwords are stored as salted scrypt hashes. A session is an HttpOnly, `SameSite=Strict` cookie that lasts eight hours (`BIMA_SESSION_TTL_MINUTES`). The server stores only a hash of the session token. Sign-in allows 5 failed attempts per username and 20 per client address in 15 minutes, then answers 429 until the window passes; at most two password checks run at once. These limits are held in memory, so run one API process. An open progress stream re-checks the session at every 15-second heartbeat and closes once the officer signs out, the session expires or the officer is disabled. The cookie is always marked Secure unless `BIMA_COOKIE_SECURE=0` is set for plain-HTTP local development. CORS allows only `BIMA_FRONTEND_ORIGIN` (default `http://localhost:5173,http://127.0.0.1:5173`). The Vite dev server proxies `/api`, so the browser treats the API as the same origin and sends the cookie. Every POST must come from one of those origins or from the API's own origin, judged by `Origin` (or `Referer`); other browser origins, including sibling subdomains that `SameSite=Strict` would still let through, get 403. The Vite proxy keeps the browser's `Host`, so its requests count as same-origin. Attachments are downloaded through the authenticated `/api/documents/{id}` route only.

### PDF limits

Each PDF is parsed by a worker process (`python -m graph.pdf`), one at a time, under these limits:

- a 20-second time limit (`BIMA_PDF_TIMEOUT_SECONDS`) and a 512 MB memory limit (`BIMA_PDF_MEMORY_MB`). If the worker cannot apply its CPU and memory limits, it reports the PDF as unavailable without parsing it;
- only the resolved absolute path of a registered claim attachment is passed to the worker;
- at most 10 MB and 30 pages. The page count is verified by walking the page tree inside the worker; the declared `/Count` is not trusted;
- at most 4,000 characters a page and 20,000 a document, stopped during extraction.

Coverage is tracked page by page. Pages without a text layer, including scanned pages behind a text cover sheet, are rendered for the vision model, up to three per PDF. Any page that is neither read nor rendered is listed as not inspected, which is an evidence gap. A PDF that fails, times out or breaks a limit is marked unavailable or too large. It becomes missing evidence, and the claim goes to manual review.

### Other ports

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

The evaluation runs each of the 20 synthetic scenarios in `eval/scenarios/` through the full investigation, offline. The scenarios cover:

- a routine claim;
- a loss outside the policy term;
- a police report mismatch;
- missing documents;
- a stale repair quote;
- claims above the vehicle value, including KES 3,201,000 against KES 3,200,000;
- one high-risk check, and three;
- an unavailable source;
- a conflicting second police abstract;
- a truncated PDF;
- a missing expiry check;
- a PDF with injected instructions;
- a critical fraud result alongside missing evidence;
- attachments whose extracted number has the wrong format or whose name belongs to someone else;
- attachment readings with a blank number or date;
- a claim with no prefilled document fields, as the web form submits it, checked from the attachments alone;
- mixed PDFs with a text cover sheet and scanned pages, one fully covered and one with a page beyond the vision limit.

The agents follow a scripted tool plan that, like a real agent, validates the numbers the attachments return and checks each dated attachment's own date. Attachments are real files, including small PDFs, and the extraction and vision models are replaced by fixed fakes. The run needs no credentials and gives the same result each time. Importing `eval/run.py` changes nothing; credentials are blanked only while the evaluation runs.

Each scenario lists the evidence it requires: a status and reference, or a reason for review. A case passes only when its routing, all of its required evidence, and its evidence completeness (complete or with a gap) match the scenario. The command writes `eval/out/<git-sha>.json`, with the code version, hashes of the mock data and rule files, per-case results and a confusion matrix. It reports evidence completeness, counting unavailable items as incomplete. At the time of writing, all 20 cases pass. Only 6 of the 20 cases have complete evidence, by design, and 96.5% of evidence items were checked or found in conflict. The command exits with an error if any case fails or if an incomplete case reaches standard review.

## Explore the architecture

- [Investigation workflow](docs/investigation-workflow.md) shows the execution order from the compiled LangGraph workflow.
- [Graphify report](graphify-out/GRAPH_REPORT.md) and [interactive graph](graphify-out/graph.html) show code dependencies. Open the HTML file in a browser from your local clone.

Refresh both maps after changing the workflow or its supporting code. The refresh reads project code and compiles the workflow without running an investigation.

```bash
bash scripts/update-architecture.sh
GRAPHIFY_NO_AUTO_REFRESH=1 uv tool run --from graphifyy==0.9.129 graphify explain run_damage
```
