"""Offline, reproducible evaluation of claim routing over synthetic scenarios.

Each scenario runs the full LangGraph investigation. The seven agents get a
scripted model that requests a fixed tool plan, so the real tools, fixture
repositories, evidence checks, risk aggregation and routing all run without
model or SMS credentials.

    uv run --no-sync python eval/run.py

Writes eval/out/<git-sha>.json and exits non-zero if a case misroutes.
"""

import os

# Never reach a live model or SMS gateway from an evaluation run.
for _key in ("GROQ_API_KEY", "GOOGLE_API_KEY", "AT_API_KEY", "AT_USERNAME"):
    os.environ[_key] = ""

import hashlib
from datetime import date, timedelta
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from graph import llm as llm_config  # noqa: E402
from graph import vision  # noqa: E402
from graph.investigation_limits import MAX_MODEL_ATTEMPTS, MAX_TOOL_ROUNDS, InvestigationBudget, active_budget  # noqa: E402
from graph.main import compiled_main  # noqa: E402
from graph.sub_graphs import (  # noqa: E402
    customer_history,
    damage_assessment,
    document_intelligence,
    fraud_investigation,
    police_report_verification,
    policy_intelligence,
    vehicle_intelligence,
)

SCENARIO_DIR = ROOT / "eval" / "scenarios"
OUT_DIR = ROOT / "eval" / "out"
MOCK_DATA = ROOT / "graph" / "mock-data"
RULE_FILES = [
    "graph/evidence.py",
    "graph/aggregator/risk.py",
    "graph/recommendation/risk.py",
    *(f"graph/{domain}/risk.py" for domain in ("vehicle", "policy", "customer", "document", "police", "damage", "fraud")),
]
ROUTES = ["STANDARD_REVIEW", "MANUAL_REVIEW"]

AGENTS = {
    "vehicle": vehicle_intelligence,
    "policy": policy_intelligence,
    "customer": customer_history,
    "document": document_intelligence,
    "police": police_report_verification,
    "damage": damage_assessment,
    "fraud": fraud_investigation,
}
TOOLS = {
    tool.name: tool
    for module in AGENTS.values()
    for name, value in vars(module).items()
    if name.startswith("_") and name.endswith("_tools") and isinstance(value, list)
    for tool in value
}

BASE_CLAIM = {
    "claim_id": "eval",
    "vehicle_registration": "KCA 001A",
    "customer_id": "CUS-001",
    "policy_number": "POL-001",
    "police_report_number": "OB-2025-001",
    "incident_date": "2025-06-01",
    "damage_description": "Synthetic front bumper and headlight damage.",
    "claim_amount": 45000,
    "market_value": 3200000,
    "customer_name": "Synthetic Claimant",
    "customer_email": "",
    "customer_phone": "",
}
DOCUMENTS = {
    "ID Card": ("id_card", "ID-FIXTURE01", {"full_name": "Synthetic Claimant"}),
    "Police Abstract": ("police_abstract", "OB-2025-001", {"officer_name": "Synthetic Officer"}),
    "P50 Form": ("p50_form", "P50-FIXTURE01", {"claimant_name": "Synthetic Claimant"}),
    "Driving License": ("driving_license", "DL-FIXTURE01", {"full_name": "Synthetic Claimant"}),
}
# Abstracts and P50 forms expire, so fixtures carry a date a few days before the run.
RECENT = (date.today() - timedelta(days=3)).isoformat()
DATED_DOCUMENTS = ("Police Abstract", "P50 Form")
CLEAN_VISION = {
    "valid": True, "name_match": True, "extracted_name": "Synthetic Claimant", "document_number": "",
    "document_date": "", "completeness": "complete", "suspicious": False, "embedded_instructions": False,
    "reason": "Synthetic fixture.", "pages": [1],
}


def scripted_model(calls: list[tuple[str, dict]]) -> Callable:
    """Request every planned tool in one round, then finish."""
    def respond(messages, **kwargs):
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(content="Finished scripted checks.")
        if not calls:
            return AIMessage(content="No checks were available.")
        return AIMessage(content="", tool_calls=[
            {"name": tool, "args": args, "id": f"eval-{index}"} for index, (tool, args) in enumerate(calls)
        ])
    return respond


def default_plans(claim: dict, documents: list[str], attachments: dict[str, str]) -> dict[str, list[tuple[str, dict]]]:
    registration, customer = claim["vehicle_registration"], claim["customer_id"]
    policy, report = claim["policy_number"], claim["police_report_number"]
    records = [{"doc_type": kind, "fields": DOCUMENTS[kind][2]} for kind in documents]
    return {
        "vehicle": [
            ("lookup_vehicle", {"registration_number": registration}),
            ("lookup_vehicle_policy", {"registration_number": registration, "policy_number": policy}),
            ("lookup_vehicle_theft_registry", {"registration_number": registration}),
        ],
        "policy": [
            ("lookup_policy", {"policy_number": policy}),
            ("check_policy_coverage", {"policy_number": policy, "vehicle_registration": registration}),
            ("check_policy_payment", {"policy_number": policy}),
            ("validate_policy_status", {"policy_number": policy}),
        ],
        "customer": [(tool, {"customer_id": customer}) for tool in ("lookup_customer", "check_customer_claims", "check_kyc_status")],
        "police": [
            ("verify_police_report", {"report_number": report}),
            ("check_report_date_consistency", {"report_number": report, "incident_date": claim["incident_date"]}),
            ("check_report_vehicle_match", {"report_number": report, "vehicle_registration": registration}),
            ("check_report_customer_match", {"report_number": report, "customer_id": customer}),
        ],
        "damage": [("estimate_repair_cost", {"registration_number": registration})],
        "fraud": [
            ("check_entity_blacklist", {"entity_type": "Customer", "entity_id": customer}),
            ("check_entity_blacklist", {"entity_type": "Vehicle", "entity_id": registration}),
            ("evaluate_fraud_rules", {"customer_id": customer, "vehicle_reg": registration, "policy_number": policy}),
            ("cross_reference_claim", {
                "customer_id": customer, "claim_amount": claim["claim_amount"], "market_value": claim["market_value"],
            }),
        ],
        "document": [
            ("validate_document_format", {"doc_type": kind, "doc_number": DOCUMENTS[kind][1]}) for kind in documents
        ] + [
            ("analyze_document_image", {"doc_type": kind, "image_path": path, "customer_name": claim["customer_name"]})
            for kind, path in attachments.items()
        ] + [
            ("check_document_expiry", {"doc_type": kind, "document_date": RECENT})
            for kind in attachments if kind in DATED_DOCUMENTS
        ] + [("check_claimant_name_consistency", {"documents": json.dumps(records)})],
    }


def _unavailable(name: str) -> Callable:
    def respond(*args, **kwargs):
        return json.dumps({"error": f"{name} source is unavailable"})
    return respond


def _synthetic_record(payload: dict) -> Callable:
    def respond(*args, **kwargs):
        return json.dumps(payload)
    return respond


def run_case(scenario: dict) -> dict:
    """Run one scenario through the full graph and summarise the routing and evidence."""
    claim = {**BASE_CLAIM, **scenario.get("claim", {})}
    documents = scenario.get("submitted_documents", list(DOCUMENTS))
    uploaded = scenario.get("uploaded_documents", documents)
    folder = Path(tempfile.mkdtemp(prefix=f"bima-eval-{scenario['id']}-"))
    attachments = {kind: str(folder / f"{DOCUMENTS[kind][0]}.png") for kind in uploaded}
    for path in attachments.values():
        Path(path).write_bytes(b"synthetic attachment")

    plans = default_plans(claim, documents, attachments)
    for domain, skipped in scenario.get("skip_tools", {}).items():
        plans[domain] = [call for call in plans[domain] if call[0] not in skipped]
    for domain, calls in scenario.get("extra_tools", {}).items():
        plans[domain] += [(tool, args) for tool, args in calls]

    state = {
        **claim,
        "documents_submitted": [{"doc_type": kind, "fields": DOCUMENTS[kind][2]} for kind in documents],
        "received_document_types": list(uploaded),
        "uploaded_document_paths": list(attachments.values()),
        "uploaded_document_types": [DOCUMENTS[kind][0] for kind in uploaded],
    }
    by_path = {path: kind for kind, path in attachments.items()}

    def vision_reply(path: str, prompt: str) -> str:
        kind = by_path[path]
        return json.dumps({
            **CLEAN_VISION, "document_number": DOCUMENTS[kind][1],
            "document_date": RECENT if kind in DATED_DOCUMENTS else "", **scenario.get("vision", {}),
        })

    with ExitStack() as stack:
        for domain, module in AGENTS.items():
            stack.enter_context(patch.object(module, "invoke_with_fallback", scripted_model(plans[domain])))
        stack.enter_context(patch("graph.document.tools.analyze_image", side_effect=vision_reply))
        for name in scenario.get("unavailable_tools", []):
            stack.enter_context(patch.object(TOOLS[name], "func", _unavailable(name)))
        # Synthetic registry responses for records the bundled fixtures do not contain.
        for name, payload in scenario.get("tool_results", {}).items():
            stack.enter_context(patch.object(TOOLS[name], "func", _synthetic_record(payload)))
        # Any unscripted model call would exceed this budget and fail the case.
        token = active_budget.set(InvestigationBudget(
            max_attempts=0, allowed_image_paths=frozenset(Path(path).resolve() for path in attachments.values()),
        ))
        stack.callback(active_budget.reset, token)
        stack.callback(shutil.rmtree, folder, True)
        result = compiled_main.invoke(state)

    evidence = result.get("evidence", [])
    statuses = Counter(item.get("status", "unlabelled") for item in evidence)
    unknown = sorted(domain for domain, entry in result.get("breakdown", {}).items() if entry["level"] == "UNKNOWN")
    expected = scenario["expected"]
    actual_routing = result.get("final_recommendation", "")
    return {
        "id": scenario["id"],
        "category": scenario.get("category", ""),
        "expected_routing": expected["routing"],
        "actual_routing": actual_routing,
        "passed": actual_routing == expected["routing"],
        "expected_complete": expected.get("complete", True),
        "actual_complete": not unknown and not statuses["missing"],
        "unknown_domains": unknown,
        "overall_risk_level": result.get("overall_risk_level", ""),
        "overall_risk_score": result.get("overall_risk_score", 0),
        "breakdown": result.get("breakdown", {}),
        "override_reason": result.get("override_reason", ""),
        "evidence_items": len(evidence),
        "evidence_with_source": sum(1 for item in evidence if item.get("source")),
        "evidence_status": dict(sorted(statuses.items())),
        "missing_evidence": [f"{item.get('domain')}: {item.get('value')}" for item in evidence if item.get("status") == "missing"],
    }


def load_scenarios() -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(SCENARIO_DIR.glob("*.json"))]


def _sha256_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def manifest() -> dict:
    dirty = [line for line in _git("status", "--porcelain").splitlines() if "eval/out/" not in line]
    return {
        "git_sha": _git("rev-parse", "HEAD") or "unknown",
        "git_dirty": bool(dirty),
        "mock_data_sha256": _sha256_files(sorted(MOCK_DATA.rglob("*.json"))),
        "rule_files_sha256": {name: _sha256_files([ROOT / name]) for name in RULE_FILES},
        "scenarios_sha256": _sha256_files(sorted(SCENARIO_DIR.glob("*.json"))),
        "model_config": {
            "mode": "scripted-offline",
            "text_models": {"gemini": llm_config.GOOGLE_MODELS, "groq": llm_config.GROQ_MODELS},
            "vision_model": vision.VISION_MODEL,
            "max_model_attempts": MAX_MODEL_ATTEMPTS,
            "max_tool_rounds": MAX_TOOL_ROUNDS,
        },
    }


def evaluate(scenarios: list[dict] | None = None) -> dict:
    cases = [run_case(scenario) for scenario in (scenarios or load_scenarios())]
    labels = sorted({*ROUTES, *(case["expected_routing"] for case in cases), *(case["actual_routing"] for case in cases)})
    matrix = {expected: {actual: 0 for actual in labels} for expected in labels}
    for case in cases:
        matrix[case["expected_routing"]][case["actual_routing"]] += 1
    total_evidence = sum(case["evidence_items"] for case in cases)
    return {
        "manifest": manifest(),
        "summary": {
            "cases": len(cases),
            "passed": sum(case["passed"] for case in cases),
            "accuracy": round(sum(case["passed"] for case in cases) / len(cases), 4) if cases else 0.0,
            "incomplete_routed_to_standard_review": [
                case["id"] for case in cases
                if (not case["expected_complete"] or not case["actual_complete"]) and case["actual_routing"] == "STANDARD_REVIEW"
            ],
            "evidence_source_share": round(sum(case["evidence_with_source"] for case in cases) / total_evidence, 4)
            if total_evidence else 0.0,
        },
        "confusion_matrix": {"labels": labels, "rows_expected_columns_actual": matrix},
        "cases": cases,
    }


def main() -> int:
    report = evaluate()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{report['manifest']['git_sha']}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    for case in report["cases"]:
        mark = "PASS" if case["passed"] else "FAIL"
        print(f"{mark}  {case['id']:<32} expected {case['expected_routing']:<16} actual {case['actual_routing']:<16} "
              f"risk {case['overall_risk_level']:<8} unknown {','.join(case['unknown_domains']) or '-'}")
    summary = report["summary"]
    print(f"\n{summary['passed']}/{summary['cases']} cases routed as expected; "
          f"evidence with a source: {summary['evidence_source_share']:.1%}")
    print(f"Wrote {path.relative_to(ROOT)}")
    return 0 if summary["passed"] == summary["cases"] and not summary["incomplete_routed_to_standard_review"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
