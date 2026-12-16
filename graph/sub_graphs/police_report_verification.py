import json
import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from graph.evidence import matching_evidence_messages, missing_tool_evidence, require_evidence
from graph.investigation_limits import should_run_tools
from graph.llm import invoke_with_fallback, summarize_with_fallback
from graph.police.state import PoliceOutputState
from graph.police.tools import (
    verify_police_report,
    check_report_date_consistency,
    validate_reporting_station,
    verify_officer_details,
    check_report_vehicle_match,
    check_report_customer_match,
    calculate_police_risk,
)
from graph.police.risk import compute_police_risk, compute_confidence, build_findings_and_evidence

SYSTEM_PROMPT = """\
You are a professional police report verification specialist for a motor insurance company.
Your role is to conduct a thorough investigation of a police report submitted in support of an insurance claim.

You must investigate the following areas systematically:

1. **Report existence** — Verify the police report exists in the database using `verify_police_report`.
2. **Report status** — Check whether the report status is "Valid" (not flagged as invalid/fraudulent).
3. **Date consistency** — Use `check_report_date_consistency` to calculate the gap between the incident date and the report date. A gap >14 days is concerning.
4. **Reporting station** — Use `validate_reporting_station` to confirm the station is a recognised police station.
5. **Officer details** — Use `verify_officer_details` to validate the officer's badge against known NPS records.
6. **Vehicle match** — Use `check_report_vehicle_match` to confirm the report references the correct vehicle.
7. **Customer match** — Use `check_report_customer_match` to confirm the report was filed by the same customer making the claim.
8. **Final risk assessment** — After gathering all evidence, call `calculate_police_risk` with ALL findings to obtain the risk score, risk level, and recommendation.

Follow this order. Do not skip steps.
Do not assume any information — rely exclusively on tool outputs.
When you have all the evidence, call `calculate_police_risk` to produce the final assessment.
"""


class PoliceReportVerificationState(TypedDict):
    police_report_number: str
    vehicle_registration: str
    incident_date: str
    customer_id: str

    messages: Annotated[list, operator.add]

    report_found: bool
    report_valid: bool
    report_number: str
    incident_type: str
    incident_date: str
    report_date: str
    days_between_incident_and_report: int
    date_gap_acceptable: bool
    reporting_station: str
    station_valid: bool
    officer_name: str
    officer_badge: str
    officer_verified: bool
    findings: str
    report_matches_vehicle: bool
    report_matches_customer: bool
    police_risk_score: int
    police_risk_level: str
    recommendation: str
    findings_list: list[str]
    evidence: list[dict]
    confidence: float
    summary: str


_police_tools = [
    verify_police_report,
    check_report_date_consistency,
    validate_reporting_station,
    verify_officer_details,
    check_report_vehicle_match,
    check_report_customer_match,
    calculate_police_risk,
]

_police_tool_map = {t.name: t for t in _police_tools}


def initialize(state: PoliceReportVerificationState) -> dict:
    instruction = (
        f"Conduct a full police report verification for report **{state['police_report_number']}** "
        f"submitted by customer **{state['customer_id']}** for vehicle **{state['vehicle_registration']}** "
        f"alleging incident on **{state['incident_date']}**.\n\n"
        f"Proceed step by step through all investigation areas."
    )
    return {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=instruction),
        ]
    }


def agent(state: PoliceReportVerificationState) -> dict:
    response = invoke_with_fallback(
        state["messages"], default_provider="gemini", tools=_police_tools,
    )
    return {"messages": [response] if response is not None else []}


def should_continue(state: PoliceReportVerificationState) -> Literal["continue", "END"]:
    return "continue" if should_run_tools(state["messages"]) else "END"


def _extract_tool_data(messages: list) -> dict:
    data = {
        "report_found": False,
        "report_valid": False,
        "report_number": "",
        "incident_type": "",
        "incident_date": "",
        "report_date": "",
        "days_between_incident_and_report": 0,
        "date_gap_acceptable": True,
        "reporting_station": "",
        "station_valid": False,
        "officer_name": "",
        "officer_badge": "",
        "officer_verified": False,
        "findings": "",
        "report_matches_vehicle": False,
        "report_matches_customer": False,
    }

    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            content = json.loads(msg.content)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if not isinstance(content, dict):
            continue

        tool_name = msg.name

        if tool_name == "verify_police_report" and content.get("found"):
            data["report_found"] = True
            data["report_number"] = content.get("report_number", "")
            data["report_valid"] = content.get("status", "").lower() == "valid"
            data["incident_type"] = content.get("incident_type", "")
            data["reporting_station"] = content.get("reporting_station", "")
            data["officer_name"] = content.get("officer_name", "")
            data["officer_badge"] = content.get("officer_badge", "")
            data["findings"] = content.get("findings", "")
            data["report_date"] = content.get("report_date", "")
            data["incident_date"] = content.get("incident_date", "")

        elif tool_name == "check_report_date_consistency" and content.get("found"):
            data["days_between_incident_and_report"] = content.get("days_between", 0)
            data["date_gap_acceptable"] = content.get("acceptable", True)

        elif tool_name == "validate_reporting_station" and content.get("found"):
            data["station_valid"] = content.get("valid", False)

        elif tool_name == "verify_officer_details" and content.get("found"):
            data["officer_verified"] = content.get("verified", False)

        elif tool_name == "check_report_vehicle_match" and content.get("found"):
            data["report_matches_vehicle"] = content.get("matches", False)

        elif tool_name == "check_report_customer_match" and content.get("found"):
            data["report_matches_customer"] = content.get("matches", False)

    return data


def parse_output(state: PoliceReportVerificationState) -> dict:
    messages = matching_evidence_messages(state.get("messages", []), {
        "report_number": state.get("police_report_number"),
        "provided_registration": state.get("vehicle_registration"),
        "provided_customer_id": state.get("customer_id"),
    })

    data = _extract_tool_data(messages)

    risk_result = compute_police_risk(data)

    findings, evidence = build_findings_and_evidence(data)

    for f in risk_result.get("findings", []):
        if f not in findings:
            findings.append(f)
    for e in risk_result.get("evidence", []):
        if e not in evidence:
            evidence.append(e)

    confidence = compute_confidence(data)

    lines = [f"Police Report Verification Summary for {data.get('report_number', 'Unknown')}"]
    lines.append("")
    lines.append(f"Report found: {data['report_found']}")
    lines.append(f"Report valid: {data['report_valid']}")
    lines.append(f"Incident type: {data['incident_type']}")
    lines.append(f"Incident date: {data['incident_date']}")
    lines.append(f"Report date: {data['report_date']}")
    lines.append(f"Days between incident and report: {data['days_between_incident_and_report']}")
    lines.append(f"Date gap acceptable: {data['date_gap_acceptable']}")
    lines.append(f"Reporting station: {data['reporting_station']}")
    lines.append(f"Station valid: {data['station_valid']}")
    lines.append(f"Officer: {data['officer_name']} (Badge: {data['officer_badge']})")
    lines.append(f"Officer verified: {data['officer_verified']}")
    lines.append(f"Report matches vehicle: {data['report_matches_vehicle']}")
    lines.append(f"Report matches customer: {data['report_matches_customer']}")
    lines.append("")
    lines.append(f"Risk Score: {risk_result['risk_score']} / 100")
    lines.append(f"Risk Level: {risk_result['risk_level']}")
    lines.append(f"Recommendation: {risk_result['recommendation']}")
    lines.append("")
    lines.append("Provide a concise professional investigation summary (2-3 sentences).")

    summary_prompt = "\n".join(lines)

    summary_text = summarize_with_fallback(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=summary_prompt)],
    )

    if not summary_text or not summary_text.strip():
        summary_text = f"Police report verification complete. Recommendation: {risk_result['recommendation']}."

    report = {"found": True, "report_number": state.get("police_report_number", "")}
    gaps = missing_tool_evidence(messages, [
        ("police record lookup", "verify_police_report", report),
        ("loss and report date comparison", "check_report_date_consistency", {
            **report, "incident_date": state.get("incident_date", ""),
        }),
        ("report-to-vehicle comparison", "check_report_vehicle_match", {
            **report, "provided_registration": state.get("vehicle_registration", ""),
        }),
        ("report-to-claimant comparison", "check_report_customer_match", {
            **report, "provided_customer_id": state.get("customer_id", ""),
        }),
    ])

    result = {
        "report_found": data["report_found"],
        "report_valid": data["report_valid"],
        "report_number": data["report_number"],
        "incident_type": data["incident_type"],
        "incident_date": data["incident_date"],
        "report_date": data["report_date"],
        "days_between_incident_and_report": data["days_between_incident_and_report"],
        "date_gap_acceptable": data["date_gap_acceptable"],
        "reporting_station": data["reporting_station"],
        "station_valid": data["station_valid"],
        "officer_name": data["officer_name"],
        "officer_badge": data["officer_badge"],
        "officer_verified": data["officer_verified"],
        "findings": data["findings"],
        "report_matches_vehicle": data["report_matches_vehicle"],
        "report_matches_customer": data["report_matches_customer"],
        "police_risk_score": risk_result["risk_score"],
        "police_risk_level": risk_result["risk_level"],
        "recommendation": risk_result["recommendation"],
        "findings_list": findings,
        "evidence": evidence,
        "confidence": confidence,
        "summary": summary_text,
    }
    return require_evidence(result, "police", gaps, messages, {"report_number": state.get("police_report_number", "")})


builder = StateGraph(
    PoliceReportVerificationState,
    output_schema=PoliceOutputState,
)

tool_nodes = ToolNode(tools=_police_tools)

builder.add_node("initialize", initialize)
builder.add_node("agent", agent)
builder.add_node("tools", tool_nodes)
builder.add_node("parse_output", parse_output)

builder.add_edge(START, "initialize")
builder.add_edge("initialize", "agent")
builder.add_conditional_edges(
    "agent",
    should_continue,
    {"continue": "tools", "END": "parse_output"},
)
builder.add_edge("tools", "agent")
builder.add_edge("parse_output", END)

compiled_police_report_verification = builder.compile()
compiled_police_report_verification.default_recursion_limit = 50
