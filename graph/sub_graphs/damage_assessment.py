import json
import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from graph.evidence import matching_evidence_messages, record_date, require_evidence, tool_result
from graph.investigation_limits import should_run_tools
from graph.llm import invoke_with_fallback, summarize_with_fallback
from graph.damage.state import DamageOutputState
from graph.damage.tools import (
    assess_damage_severity,
    estimate_repair_cost,
    check_total_loss,
    get_garage_details,
    compare_garage_quotes,
    check_prior_damage,
    analyze_damage_photo,
    calculate_damage_risk,
)
from graph.damage.risk import compute_risk_score, compute_confidence, build_findings_and_evidence


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a professional damage assessment specialist for a motor insurance company.
Your role is to conduct a thorough damage assessment of a vehicle involved in an insurance claim.

You must investigate the following areas systematically:

1. **Damage severity** — Assess the severity of damage using `assess_damage_severity`.
2. **Repair cost estimation** — Get the estimated repair cost, parts required, and repair time using `estimate_repair_cost`.
3. **Total loss check** — Determine if the vehicle is a total loss using `check_total_loss`.
4. **Garage details** — Get the assigned garage name, accreditation, location, and rating using `get_garage_details`.
5. **Quote comparison** — Compare quotes from multiple garages if available using `compare_garage_quotes`.
6. **Prior damage check** — Check for any prior unrepaired damage using `check_prior_damage`.
7. **Vision Analysis** — If uploaded_document_paths are provided with damage photos, call `analyze_damage_photo` for each image to estimate severity and affected parts from the actual photo.
8. **Final risk assessment** — After gathering all evidence, call `calculate_damage_risk` with ALL findings to obtain the risk score, risk level, and recommendation.

Follow this order. Do not skip steps.
Do not assume any information — rely exclusively on tool outputs.
When you have all the evidence, call `calculate_damage_risk` to produce the final assessment.
"""

# ---------------------------------------------------------------------------
# Full state (input + runtime + output)
# ---------------------------------------------------------------------------


class DamageAssessmentState(TypedDict):
    incident_date: str
    vehicle_registration: str
    market_value: float
    damage_description: str
    uploaded_document_paths: list[str]
    uploaded_document_types: list[str]

    messages: Annotated[list, operator.add]

    damage_assessed: bool
    severity: str
    estimated_repair_cost: float
    vehicle_market_value: float
    repair_to_value_ratio: float
    is_total_loss: bool
    repair_time_days: int
    parts_required: list[str]
    garage_name: str
    garage_accreditation: str
    multiple_quotes: bool
    quote_variance_pct: float
    has_prior_unrepaired_damage: bool
    damage_risk_score: int
    damage_risk_level: str
    recommendation: str
    findings: list[str]
    evidence: list[dict]
    confidence: float
    summary: str


# ---------------------------------------------------------------------------
# Tools list + model + tool map
# ---------------------------------------------------------------------------

_damage_tools = [
    assess_damage_severity,
    estimate_repair_cost,
    check_total_loss,
    get_garage_details,
    compare_garage_quotes,
    check_prior_damage,
    analyze_damage_photo,
    calculate_damage_risk,
]

_damage_tool_map = {t.name: t for t in _damage_tools}


# ---------------------------------------------------------------------------
# Node: initialize
# ---------------------------------------------------------------------------


def initialize(state: DamageAssessmentState) -> dict:
    image_paths = state.get("uploaded_document_paths", [])
    image_types = state.get("uploaded_document_types", [])
    damage_photos = [p for p, t in zip(image_paths, image_types) if "damage" in t.lower()] if image_paths else []
    vision_note = ""
    if damage_photos:
        vision_note = f"\n\nDamage photos uploaded — analyze them with `analyze_damage_photo`:\n" + "\n".join(f"  - {p}" for p in damage_photos)

    instruction = (
        f"Conduct a full damage assessment for vehicle **{state['vehicle_registration']}** "
        f"with market value KSh {state.get('market_value', 0):,.0f} and "
        f"damage description: {state.get('damage_description', 'Not provided')}.{vision_note}\n\n"
        f"Proceed step by step through all investigation areas."
    )
    return {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=instruction),
        ]
    }


# ---------------------------------------------------------------------------
# Node: agent (LLM call — may return tool_calls)
# ---------------------------------------------------------------------------


def agent(state: DamageAssessmentState) -> dict:
    """Call the LLM with the current messages and return its response."""

    response = invoke_with_fallback(
        state["messages"], default_provider="gemini", tools=_damage_tools,
    )
    return {"messages": [response] if response is not None else []}


# ---------------------------------------------------------------------------
# Router: continue to tools or finish
# ---------------------------------------------------------------------------


def should_continue(state: DamageAssessmentState) -> Literal["continue", "END"]:
    return "continue" if should_run_tools(state["messages"]) else "END"


# ---------------------------------------------------------------------------
# Node: parse_results
# ---------------------------------------------------------------------------


def _extract_tool_data(messages: list) -> dict:
    """Walk all tool messages and extract structured data from each."""
    data = {
        "repair_estimate_found": False,
        "garage_identified": False,
        "severity_assessed": False,
        "vehicle_value_known": False,
        "parts_identified": False,
        "multiple_quotes_available": False,
        "prior_damage_checked": False,
        "accreditation_verified": False,
        "severity": "Unknown",
        "estimated_repair_cost": 0.0,
        "vehicle_market_value": 0.0,
        "repair_to_value_ratio": 0.0,
        "is_total_loss": False,
        "repair_time_days": 0,
        "parts_required": [],
        "garage_name": "",
        "garage_accreditation": "",
        "multiple_quotes": False,
        "quote_variance_pct": 0.0,
        "has_prior_unrepaired_damage": False,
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

        if tool_name == "assess_damage_severity" and content.get("found"):
            data["severity_assessed"] = True
            data["severity"] = content.get("severity", "Unknown")
            data["is_total_loss"] = content.get("is_total_loss", False)

        elif tool_name == "estimate_repair_cost" and content.get("found"):
            data["repair_estimate_found"] = True
            data["estimated_repair_cost"] = float(content.get("estimated_cost", 0))
            data["repair_time_days"] = content.get("repair_time_days", 0)
            data["parts_required"] = content.get("parts_required", [])
            if content.get("parts_required"):
                data["parts_identified"] = True

        elif tool_name == "check_total_loss" and content.get("found"):
            data["is_total_loss"] = content.get("is_total_loss", data["is_total_loss"])
            data["repair_to_value_ratio"] = float(content.get("repair_to_value_ratio", 0))
            data["vehicle_market_value"] = float(content.get("vehicle_value", 0))
            if content.get("vehicle_value", 0) > 0:
                data["vehicle_value_known"] = True

        elif tool_name == "get_garage_details" and content.get("found"):
            data["garage_identified"] = True
            data["garage_name"] = content.get("garage_name", "")
            data["garage_accreditation"] = content.get("accreditation", "")
            if content.get("accreditation"):
                data["accreditation_verified"] = True

        elif tool_name == "compare_garage_quotes" and content.get("found"):
            data["multiple_quotes"] = content.get("multiple_quotes", False)
            data["quote_variance_pct"] = float(content.get("quote_variance_pct", 0))
            if data["multiple_quotes"]:
                data["multiple_quotes_available"] = True

        elif tool_name == "check_prior_damage" and content.get("found"):
            data["prior_damage_checked"] = True
            data["has_prior_unrepaired_damage"] = content.get("has_prior_unrepaired_damage", False)

    return data


def parse_output(state: DamageAssessmentState) -> dict:
    messages = matching_evidence_messages(state.get("messages", []), {"registration_number": state.get("vehicle_registration")})

    # 1. Extract all deterministic data from tool messages
    data = _extract_tool_data(messages)

    # 2. Compute risk score, level, recommendation
    risk_result = compute_risk_score(data)

    # 3. Build findings and evidence
    findings, evidence = build_findings_and_evidence(data)

    # Merge with risk-specific findings/evidence
    for f in risk_result.get("findings", []):
        if f not in findings:
            findings.append(f)
    for e in risk_result.get("evidence", []):
        if e not in evidence:
            evidence.append(e)

    # 4. Compute deterministic confidence
    conf_data = {
        **data,
        "repair_estimate_found": data["repair_estimate_found"],
        "garage_identified": data["garage_identified"],
    }
    confidence = compute_confidence(conf_data)

    # 5. Build a concise context for the summary LLM call
    lines = [f"Damage Assessment Summary for {state.get('vehicle_registration', 'Unknown')}"]
    lines.append("")
    lines.append(f"Severity: {data['severity']}")
    lines.append(f"Estimated repair cost: KSh {data['estimated_repair_cost']:,.0f}" if data.get('estimated_repair_cost') else "Estimated repair cost: N/A")
    lines.append(f"Vehicle market value: KSh {data['vehicle_market_value']:,.0f}" if data.get('vehicle_market_value') else "Vehicle market value: N/A")
    lines.append(f"Repair-to-value ratio: {data['repair_to_value_ratio']:.1f}%" if data.get('repair_to_value_ratio') else "Repair-to-value ratio: N/A")
    lines.append(f"Total loss: {data['is_total_loss']}")
    lines.append(f"Repair time: {data['repair_time_days']} days" if data.get('repair_time_days') else "Repair time: N/A")
    lines.append(f"Parts required: {', '.join(data['parts_required']) if data.get('parts_required') else 'None'}")
    lines.append(f"Garage: {data['garage_name']} ({data['garage_accreditation']})" if data.get('garage_name') else "Garage: N/A")
    lines.append(f"Multiple quotes: {data['multiple_quotes']}")
    lines.append(f"Quote variance: {data['quote_variance_pct']:.1f}%" if data.get('quote_variance_pct') else "Quote variance: N/A")
    lines.append(f"Prior unrepaired damage: {data['has_prior_unrepaired_damage']}")
    lines.append("")
    lines.append(f"Risk Score: {risk_result['risk_score']} / 100")
    lines.append(f"Risk Level: {risk_result['risk_level']}")
    lines.append(f"Recommendation: {risk_result['recommendation']}")
    lines.append("")
    lines.append("Provide a concise professional damage assessment summary (2-3 sentences).")

    summary_prompt = "\n".join(lines)

    summary_text = summarize_with_fallback(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=summary_prompt)],
    )

    if not summary_text or not summary_text.strip():
        summary_text = f"Damage assessment complete. Recommendation: {risk_result['recommendation']}."

    quote = tool_result(messages, "estimate_repair_cost", {
        "found": True, "registration_number": state.get("vehicle_registration", ""),
    })
    gaps = []
    if quote is None or not quote.get("estimated_cost", 0) > 0:
        gaps.append("repair estimate for the claimed vehicle")
    else:
        quote_date = record_date(quote.get("assessment_date"))
        incident_date = record_date(state.get("incident_date"))
        if quote_date is None or incident_date is None or quote_date < incident_date:
            gaps.append("repair estimate date could not be linked to this incident")
    if state.get("market_value", 0) <= 0:
        gaps.append("vehicle valuation for the repair comparison")

    result = {
        "damage_assessed": data["repair_estimate_found"] or data["severity_assessed"],
        "severity": data["severity"],
        "estimated_repair_cost": data["estimated_repair_cost"],
        "vehicle_market_value": data["vehicle_market_value"],
        "repair_to_value_ratio": data["repair_to_value_ratio"],
        "is_total_loss": data["is_total_loss"],
        "repair_time_days": data["repair_time_days"],
        "parts_required": data["parts_required"],
        "garage_name": data["garage_name"],
        "garage_accreditation": data["garage_accreditation"],
        "multiple_quotes": data["multiple_quotes"],
        "quote_variance_pct": data["quote_variance_pct"],
        "has_prior_unrepaired_damage": data["has_prior_unrepaired_damage"],
        "damage_risk_score": risk_result["risk_score"],
        "damage_risk_level": risk_result["risk_level"],
        "recommendation": risk_result["recommendation"],
        "findings": findings,
        "evidence": evidence,
        "confidence": confidence,
        "summary": summary_text,
    }
    return require_evidence(result, "damage", gaps, messages, {"registration_number": state.get("vehicle_registration", "")})


# ---------------------------------------------------------------------------
# Build sub-graph
# ---------------------------------------------------------------------------

builder = StateGraph(
    DamageAssessmentState,
    output_schema=DamageOutputState,
)

tool_nodes = ToolNode(tools=_damage_tools)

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

compiled_damage_assessment = builder.compile()
compiled_damage_assessment.default_recursion_limit = 50
