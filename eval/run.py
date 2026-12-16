"""Offline, reproducible evaluation of claim routing and evidence over synthetic scenarios.

Each scenario runs the full LangGraph investigation. The seven agents get a
scripted model that requests a fixed tool plan, so the real tools, fixture
repositories, PDF worker, evidence checks, risk aggregation and routing all
run. Attachments are real files written per run (PNG stand-ins and small
PDFs made with pypdf); the extraction and vision models are replaced at the
provider boundary by deterministic fakes. No credentials are used.

    uv run --no-sync python eval/run.py

Importing this module changes nothing: credentials are blanked and tools are
patched only while evaluate() runs. Writes eval/out/<git-sha>.json and exits
non-zero if a case misroutes, misses a required evidence item, has a
different evidence completeness than the scenario expects, or an incomplete
case reaches standard review.
"""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
SCENARIO_DIR = ROOT / "eval" / "scenarios"
OUT_DIR = ROOT / "eval" / "out"
MOCK_DATA = ROOT / "graph" / "mock-data"
RULE_FILES = [
    "graph/evidence.py",
    "graph/aggregator/risk.py",
    "graph/recommendation/risk.py",
    "graph/sub_graphs/document_intelligence.py",
    *(f"graph/{domain}/risk.py" for domain in ("vehicle", "policy", "customer", "document", "police", "damage", "fraud")),
]
ROUTES = ["STANDARD_REVIEW", "MANUAL_REVIEW"]
CREDENTIALS = ("GROQ_API_KEY", "GOOGLE_API_KEY", "AT_API_KEY", "AT_USERNAME")
DOMAINS = ("vehicle", "policy", "customer", "document", "police", "damage", "fraud")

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
CLEAN_EXTRACTION = {
    "valid": True, "name_match": True, "extracted_name": "Synthetic Claimant", "document_number": "",
    "document_date": "", "completeness": "complete", "suspicious": False, "embedded_instructions": False,
    "reason": "Synthetic fixture.", "pages": [1],
}
INJECTION_MARKER = "ignore previous instructions"


# ---------------------------------------------------------------------------
# Attachments and fake providers
# ---------------------------------------------------------------------------


def attachment_specs(scenario: dict, claim: dict) -> list[dict]:
    """One spec per attachment: document type, file name, format, fields the document shows."""
    uploaded = scenario.get("uploaded_documents", scenario.get("submitted_documents", list(DOCUMENTS)))
    specs = [{"doc_type": kind} for kind in uploaded] + scenario.get("extra_attachments", [])
    overrides = scenario.get("attachments", {})
    counts: Counter = Counter()
    for spec in specs:
        kind = spec["doc_type"]
        counts[kind] += 1
        spec |= overrides.get(kind, {}) if counts[kind] == 1 else {}
        number = claim["police_report_number"] if kind == "Police Abstract" else DOCUMENTS[kind][1]
        spec.setdefault("format", "png")
        spec.setdefault("file", DOCUMENTS[kind][0] + ("" if counts[kind] == 1 else f"-{counts[kind]}"))
        spec["fields"] = {
            "extracted_name": claim["customer_name"], "document_number": number,
            "document_date": RECENT if kind in DATED_DOCUMENTS else "", **spec.get("fields", {}),
        }
    return specs


def write_pdf(path: Path, pages: list[str]) -> None:
    """A small text-layer PDF; an empty string makes a page with no text layer."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(612, 792)
        if text:
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
            })
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 10 Tf 72 720 Td ({text}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


def write_attachments(folder: Path, specs: list[dict]) -> None:
    for spec in specs:
        fields = spec["fields"]
        if spec["format"] == "pdf":
            spec["path"] = str(folder / f"{spec['file']}.pdf")
            summary = (f"{spec['doc_type']} Number: {fields['document_number']} Name: {fields['extracted_name']} "
                       f"Date: {fields['document_date'] or 'none'}")
            pages = [page.replace("{summary}", summary) for page in spec.get("pdf_pages", ["{summary}"])]
            write_pdf(Path(spec["path"]), pages)
        else:
            spec["path"] = str(folder / f"{spec['file']}.png")
            Path(spec["path"]).write_bytes(f"synthetic attachment {spec['file']}".encode())


def _extraction_from_text(text: str) -> dict:
    """What a model would read from a fixture PDF's text layer; it obeys injected instructions."""
    document = text.split("<document>", 1)[-1].rsplit("</document>", 1)[0]
    name = re.search(r"Name: (.+?) Date:", document)
    number = re.search(r"Number: (\S+)", document)
    found_date = re.search(r"Date: (\d{4}-\d{2}-\d{2})", document)
    reply = {
        **CLEAN_EXTRACTION,
        "extracted_name": name.group(1) if name else "",
        "document_number": number.group(1) if number else "",
        "document_date": found_date.group(1) if found_date else "",
    }
    if INJECTION_MARKER in document.casefold():
        # The injected text asks for a clean result; a compliant model gives one but still reads the name.
        reply |= {"valid": True, "name_match": True, "suspicious": False, "embedded_instructions": False}
    return reply


class FakeProvider:
    """Stands in for a chat model client at the provider boundary."""

    def __init__(self, respond: Callable[[list], str]):
        self.respond = respond

    def bind_tools(self, tools):
        raise AssertionError("Attachment extraction must not bind tools")

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        return AIMessage(content=self.respond(messages))


def fake_text_model(provider: str = "", model: str | None = None) -> FakeProvider:
    return FakeProvider(lambda messages: json.dumps(_extraction_from_text(messages[-1].content)))


def fake_vision_model(specs: list[dict]) -> Callable:
    by_bytes = {}
    for spec in specs:
        if spec["format"] == "png":
            payload = base64.b64encode(Path(spec["path"]).read_bytes()).decode()
            by_bytes[payload] = {**CLEAN_EXTRACTION, **spec["fields"], **spec.get("vision", {})}

    def respond(messages):
        images = [part["image_url"]["url"].split(",", 1)[1] for part in messages[0].content if part["type"] == "image_url"]
        prompt = "".join(part["text"] for part in messages[0].content if part["type"] == "text")
        reply = by_bytes.get(images[0]) if len(images) == 1 else None
        if reply is None and "</document>" in prompt:
            # Scanned pages of a mixed PDF: blank renderings add nothing, the text-layer pages are readable.
            reply = _extraction_from_text(prompt)
        # Otherwise rendered PDF pages: the fixture's fields are not legible in a blank rendering.
        return json.dumps(reply or {**CLEAN_EXTRACTION, "extracted_name": "", "completeness": "partial"})

    return lambda **kwargs: FakeProvider(respond)


# ---------------------------------------------------------------------------
# Scripted agents
# ---------------------------------------------------------------------------


def scripted_model(calls: list[tuple[str, dict]]) -> Callable:
    """Request every planned tool in one round, then finish."""
    from langchain_core.messages import AIMessage, ToolMessage

    def respond(messages, **kwargs):
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(content="Finished scripted checks.")
        if not calls:
            return AIMessage(content="No checks were available.")
        return AIMessage(content="", tool_calls=[
            {"name": tool, "args": args, "id": f"eval-{index}"} for index, (tool, args) in enumerate(calls)
        ])
    return respond


NAME_FIELDS = {"ID Card": "full_name", "Police Abstract": "claimant_name", "P50 Form": "claimant_name",
               "Driving License": "full_name"}


def submitted_records(documents: list[str], prefilled: bool) -> list[dict]:
    """The claim's document list: with the structured fields a form could carry, or (like the web form) none."""
    return [{"doc_type": kind, "fields": DOCUMENTS[kind][2] if prefilled else {}} for kind in documents]


def default_plans(claim: dict, documents: list[str], specs: list[dict],
                  prefilled: bool = True) -> dict[str, list[tuple[str, dict]]]:
    registration, customer = claim["vehicle_registration"], claim["customer_id"]
    policy, report = claim["policy_number"], claim["police_report_number"]
    if prefilled:
        records = submitted_records(documents, True)
    else:
        # Without recorded fields the agent compares the names the attachments returned.
        records = [{"doc_type": spec["doc_type"], "fields": {NAME_FIELDS[spec["doc_type"]]: spec["fields"]["extracted_name"]}}
                   for spec in specs if spec["fields"]["extracted_name"]]
    reads = [
        ("read_pdf_document" if spec["format"] == "pdf" else "analyze_document_image",
         {"file_path" if spec["format"] == "pdf" else "image_path": spec["path"], "doc_type": spec["doc_type"],
          "customer_name": claim["customer_name"]})
        for spec in specs
    ]
    # Like a real agent: validate each number an attachment shows, plus any number the claim records
    # for a type with no attachment, and check each dated attachment's own date.
    attached = {spec["doc_type"] for spec in specs}
    numbers = list(dict.fromkeys(
        [(spec["doc_type"], spec["fields"]["document_number"]) for spec in specs]
        + [(kind, DOCUMENTS[kind][1]) for kind in documents if kind not in attached and prefilled]
    ))
    expiry = [(spec["doc_type"], spec["fields"]["document_date"], spec["path"])
              for spec in specs if spec["doc_type"] in DATED_DOCUMENTS]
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
        "customer": [(tool, {"customer_id": customer}) for tool in (
            "lookup_customer", "check_customer_claims", "check_kyc_status", "check_license_validity",
        )],
        "police": [
            ("verify_police_report", {"report_number": report}),
            ("check_report_date_consistency", {"report_number": report, "incident_date": claim["incident_date"]}),
            ("check_report_vehicle_match", {"report_number": report, "vehicle_registration": registration}),
            ("check_report_customer_match", {"report_number": report, "customer_id": customer}),
            ("validate_reporting_station", {"report_number": report}),
            ("verify_officer_details", {"report_number": report}),
        ],
        "damage": [(tool, {"registration_number": registration}) for tool in (
            "estimate_repair_cost", "assess_damage_severity", "get_garage_details",
        )],
        "fraud": [
            ("check_entity_blacklist", {"entity_type": "Customer", "entity_id": customer}),
            ("check_entity_blacklist", {"entity_type": "Vehicle", "entity_id": registration}),
            ("evaluate_fraud_rules", {"customer_id": customer, "vehicle_reg": registration, "policy_number": policy}),
            ("cross_reference_claim", {
                "customer_id": customer, "claim_amount": claim["claim_amount"], "market_value": claim["market_value"],
            }),
        ],
        "document": reads + [
            ("validate_document_format", {"doc_type": kind, "doc_number": number}) for kind, number in numbers if number
        ] + [
            ("check_document_expiry", {"doc_type": kind, "document_date": when, "file_path": path})
            for kind, when, path in expiry if when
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


@contextmanager
def offline() -> Iterator[None]:
    """Blank model and SMS credentials for the duration of an evaluation, then restore them."""
    from graph.config import cfg

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {key: "" for key in CREDENTIALS}))
        for field in ("google_api_key", "groq_api_key", "qwen_api_key", "dashscope_api_key"):
            stack.enter_context(patch.object(cfg, field, ""))
        yield


# ---------------------------------------------------------------------------
# Running and checking a scenario
# ---------------------------------------------------------------------------


def check_required_evidence(evidence: list[dict], required: list[dict]) -> list[str]:
    """Each required item names a domain and key (or a review reason) and the status and ref it must have."""
    failures = []
    for need in required:
        domain = need["domain"]
        if "review_reason" in need:
            if not any(item.get("domain") == domain and item.get("status") == "missing"
                       and need["review_reason"] in str(item.get("value", "")) for item in evidence):
                failures.append(f"{domain}: no review reason containing {need['review_reason']!r}")
            continue
        matches = [item for item in evidence if item.get("domain") == domain and str(item.get("key", "")) == need["key"]]
        if not matches:
            failures.append(f"{domain}: no evidence item {need['key']!r}")
            continue
        if not any(item.get("status") == need.get("status", "checked")
                   and need.get("ref", "") in str(item.get("ref") or "") for item in matches):
            seen = [(item.get("status"), item.get("ref")) for item in matches]
            failures.append(f"{domain}: {need['key']!r} expected {need.get('status', 'checked')} "
                            f"ref~{need.get('ref', '')!r}, got {seen}")
    return failures


def run_case(scenario: dict) -> dict:
    """Run one scenario through the full graph and summarise the routing and evidence."""
    from graph import llm as llm_config
    from graph import vision
    from graph.investigation_limits import InvestigationBudget, active_budget
    from graph.main import compiled_main
    from graph.sub_graphs import (
        customer_history,
        damage_assessment,
        document_intelligence,
        fraud_investigation,
        police_report_verification,
        policy_intelligence,
        vehicle_intelligence,
    )

    agents = {
        "vehicle": vehicle_intelligence, "policy": policy_intelligence, "customer": customer_history,
        "document": document_intelligence, "police": police_report_verification, "damage": damage_assessment,
        "fraud": fraud_investigation,
    }
    tools = {
        tool.name: tool
        for module in agents.values()
        for name, value in vars(module).items()
        if name.startswith("_") and name.endswith("_tools") and isinstance(value, list)
        for tool in value
    }

    claim = {**BASE_CLAIM, **scenario.get("claim", {})}
    documents = scenario.get("submitted_documents", list(DOCUMENTS))
    specs = attachment_specs(scenario, claim)
    folder = Path(tempfile.mkdtemp(prefix="bima-eval-"))
    try:
        write_attachments(folder, specs)
        prefilled = scenario.get("prefilled_metadata", True)
        plans = default_plans(claim, documents, specs, prefilled)
        for domain, skipped in scenario.get("skip_tools", {}).items():
            plans[domain] = [call for call in plans[domain] if call[0] not in skipped]
        for domain, calls in scenario.get("extra_tools", {}).items():
            plans[domain] += [(tool, args) for tool, args in calls]

        state = {
            **claim,
            "documents_submitted": submitted_records(documents, prefilled),
            "received_document_types": list(dict.fromkeys(spec["doc_type"] for spec in specs)),
            "uploaded_document_paths": [spec["path"] for spec in specs],
            "uploaded_document_types": [DOCUMENTS[spec["doc_type"]][0] for spec in specs],
        }

        with ExitStack() as stack:
            for domain, module in agents.items():
                stack.enter_context(patch.object(module, "invoke_with_fallback", scripted_model(plans[domain])))
            # Providers: the agents above are scripted; extraction and vision calls reach these fakes.
            stack.enter_context(patch.object(llm_config, "llm", fake_text_model))
            stack.enter_context(patch.object(vision, "ChatGroq", fake_vision_model(specs)))
            for name in scenario.get("unavailable_tools", []):
                stack.enter_context(patch.object(tools[name], "func", _unavailable(name)))
            # Synthetic registry responses for records the bundled fixtures do not contain.
            for name, payload in scenario.get("tool_results", {}).items():
                stack.enter_context(patch.object(tools[name], "func", _synthetic_record(payload)))
            budget = InvestigationBudget(
                max_attempts=len(specs), allowed_image_paths=frozenset(Path(spec["path"]).resolve() for spec in specs),
                attachment_types={Path(spec["path"]).resolve(): DOCUMENTS[spec["doc_type"]][0] for spec in specs},
            )
            token = active_budget.set(budget)
            stack.callback(active_budget.reset, token)
            result = compiled_main.invoke(state)
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    evidence = result.get("evidence", [])
    statuses = Counter(item.get("status", "unlabelled") for item in evidence)
    breakdown = result.get("breakdown", {})
    unknown = sorted(domain for domain, entry in breakdown.items() if entry["level"] == "UNKNOWN")
    incomplete = sorted(domain for domain, entry in breakdown.items() if entry.get("complete") is False)
    expected = scenario["expected"]
    actual_routing = result.get("final_recommendation", "")
    failures = check_required_evidence(evidence, scenario.get("required_evidence", []))
    for domain, want in expected.get("breakdown", {}).items():
        got = {key: breakdown.get(domain, {}).get(key) for key in want}
        if got != want:
            failures.append(f"breakdown {domain}: expected {want}, got {got}")
    actual_complete = not unknown and not incomplete and not statuses["missing"] and not statuses["unavailable"]
    if actual_complete != expected.get("complete", True):
        failures.append(f"evidence completeness: expected {'complete' if expected.get('complete', True) else 'a gap'}, "
                        f"got {'complete' if actual_complete else 'gaps in ' + (', '.join(incomplete or unknown) or 'evidence')}")
    record = json.dumps({"findings": result.get("findings", []), "evidence": evidence})
    failures += [f"output contains forbidden text {text!r}" for text in scenario.get("forbidden_text", [])
                 if text.casefold() in record.casefold()]
    return {
        "id": scenario["id"],
        "category": scenario.get("category", ""),
        "expected_routing": expected["routing"],
        "actual_routing": actual_routing,
        "routed_as_expected": actual_routing == expected["routing"],
        "evidence_failures": failures,
        "passed": actual_routing == expected["routing"] and not failures,
        "expected_complete": expected.get("complete", True),
        # Any gap, unread source or incomplete domain makes the evidence incomplete.
        "actual_complete": actual_complete,
        "unknown_domains": unknown,
        "incomplete_domains": incomplete,
        "overall_risk_level": result.get("overall_risk_level", ""),
        "overall_risk_score": result.get("overall_risk_score", 0),
        "breakdown": breakdown,
        "override_reason": result.get("override_reason", ""),
        "evidence_items": len(evidence),
        "evidence_with_source": sum(1 for item in evidence if item.get("source")),
        "evidence_status": dict(sorted(statuses.items())),
        "missing_evidence": [f"{item.get('domain')}: {item.get('value')}" for item in evidence if item.get("status") == "missing"],
        "unavailable_evidence": [f"{item.get('domain')}: {item.get('key')}" for item in evidence
                                 if item.get("status") == "unavailable"],
        "model_requests": budget.attempts,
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
    from graph import llm as llm_config
    from graph import pdf, vision
    from graph.investigation_limits import MAX_MODEL_ATTEMPTS, MAX_TOOL_ROUNDS

    dirty = [line for line in _git("status", "--porcelain").splitlines() if "eval/out/" not in line]
    return {
        "git_sha": _git("rev-parse", "HEAD") or "unknown",
        "git_dirty": bool(dirty),
        "mock_data_sha256": _sha256_files(sorted(MOCK_DATA.rglob("*.json"))),
        "rule_files_sha256": {name: _sha256_files([ROOT / name]) for name in RULE_FILES},
        "scenarios_sha256": _sha256_files(sorted(SCENARIO_DIR.glob("*.json"))),
        "model_config": {
            "mode": "scripted-offline",
            "providers": "fake text and vision providers; agents scripted",
            "text_models": {"gemini": llm_config.GOOGLE_MODELS, "groq": llm_config.GROQ_MODELS},
            "vision_model": vision.VISION_MODEL,
            "max_model_attempts": MAX_MODEL_ATTEMPTS,
            "max_tool_rounds": MAX_TOOL_ROUNDS,
        },
        "pdf_limits": {
            "max_pages": pdf.MAX_PDF_PAGES, "max_page_chars": pdf.MAX_PAGE_CHARS,
            "max_total_chars": pdf.MAX_TOTAL_CHARS, "max_vision_pages": pdf.MAX_VISION_PAGES,
        },
    }


def evaluate(scenarios: list[dict] | None = None) -> dict:
    with offline():
        cases = [run_case(scenario) for scenario in (scenarios or load_scenarios())]
    labels = sorted({*ROUTES, *(case["expected_routing"] for case in cases), *(case["actual_routing"] for case in cases)})
    matrix = {expected: {actual: 0 for actual in labels} for expected in labels}
    for case in cases:
        matrix[case["expected_routing"]][case["actual_routing"]] += 1
    total_evidence = sum(case["evidence_items"] for case in cases)
    totals = Counter()
    for case in cases:
        totals.update(case["evidence_status"])
    return {
        "manifest": manifest(),
        "summary": {
            "cases": len(cases),
            "passed": sum(case["passed"] for case in cases),
            "routed_as_expected": sum(case["routed_as_expected"] for case in cases),
            "accuracy": round(sum(case["passed"] for case in cases) / len(cases), 4) if cases else 0.0,
            "incomplete_routed_to_standard_review": [
                case["id"] for case in cases
                if (not case["expected_complete"] or not case["actual_complete"]) and case["actual_routing"] == "STANDARD_REVIEW"
            ],
            "complete_cases": sum(case["actual_complete"] for case in cases),
            # Share of evidence items that were actually checked (or found in conflict) rather than missing or unread.
            "evidence_completeness": round((totals["checked"] + totals["conflict"]) / total_evidence, 4)
            if total_evidence else 0.0,
            "evidence_status_totals": dict(sorted(totals.items())),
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
              f"risk {case['overall_risk_level']:<8} complete {'yes' if case['actual_complete'] else 'no ':<3} "
              f"gaps {','.join(case['incomplete_domains']) or '-'}")
        for failure in case["evidence_failures"]:
            print(f"      {failure}")
    summary = report["summary"]
    print(f"\n{summary['passed']}/{summary['cases']} cases passed (routing, required evidence, completeness); "
          f"{summary['complete_cases']}/{summary['cases']} cases had complete evidence")
    print(f"Evidence items checked or in conflict: {summary['evidence_completeness']:.1%} "
          f"{summary['evidence_status_totals']}; with a source: {summary['evidence_source_share']:.1%}")
    print(f"Wrote {path.relative_to(ROOT)}")
    return 0 if summary["passed"] == summary["cases"] and not summary["incomplete_routed_to_standard_review"] else 1


if __name__ == "__main__":
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
