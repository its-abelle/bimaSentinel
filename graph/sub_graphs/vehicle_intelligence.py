import json
import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from graph.evidence import matching_evidence_messages, missing_tool_evidence, require_evidence
from graph.investigation_limits import should_run_tools
from graph.llm import invoke_with_fallback, summarize_with_fallback
from graph.vehicle.state import VehicleOutputState
from graph.vehicle.tools import (
    lookup_vehicle,
    lookup_vehicle_owner,
    lookup_vehicle_claim_history,
    lookup_vehicle_accident_history,
    lookup_vehicle_writeoff_history,
    lookup_vehicle_financing,
    lookup_vehicle_blacklist,
    lookup_vehicle_policy,
    lookup_vehicle_theft_registry,
    lookup_vehicle_usage,
    lookup_vehicle_ownership_history,
    lookup_high_risk_models,
    validate_registration,
    calculate_vehicle_age,
    calculate_vehicle_depreciation,
    calculate_vehicle_risk,
)
from graph.vehicle.risk import compute_risk_score, compute_confidence, build_findings_and_evidence


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a professional vehicle investigation specialist for a motor insurance company.
Your role is to conduct a thorough investigation of a vehicle involved in an insurance claim.

You must investigate the following areas systematically:

1. **Registration** — Validate the registration number format.
2. **Vehicle existence** — Confirm the vehicle exists in the database using `lookup_vehicle`.
3. **Vehicle specifications** — Extract make, model, manufacture year, VIN, body type, fuel type, transmission, engine capacity, colour, and market value.
4. **Ownership** — Verify the registered owner using `lookup_vehicle_owner`. Compare with the claimant.
5. **Policy** — Confirm the vehicle is on the submitted policy using `lookup_vehicle_policy`.
6. **Theft** — Check the stolen vehicle registry using `lookup_vehicle_theft_registry`.
7. **Financing** — Check for outstanding loans, leases, or hire-purchase using `lookup_vehicle_financing`.
8. **Claims history** — Retrieve previous insurance claims for this vehicle using `lookup_vehicle_claim_history`.
9. **Accident history** — Retrieve accident history using `lookup_vehicle_accident_history`.
10. **Write-off history** — Check if the vehicle was declared a write-off using `lookup_vehicle_writeoff_history`.
11. **Blacklist** — Check the vehicle against the fraud blacklist using `lookup_vehicle_blacklist`.
12. **Ownership history** — Check number of previous owners using `lookup_vehicle_ownership_history`.
13. **Usage** — Determine if the vehicle is private or commercial using `lookup_vehicle_usage`.
14. **High-risk model** — Check if the model is a known theft target using `lookup_high_risk_models`.
15. **Age and depreciation** — Calculate vehicle age and depreciation using `calculate_vehicle_age` and `calculate_vehicle_depreciation`.
16. **Final risk assessment** — After gathering all evidence, call `calculate_vehicle_risk` with ALL findings to obtain the risk score, risk level, and recommendation.

Follow this order. Do not skip steps.
Do not assume any information — rely exclusively on tool outputs.
When you have all the evidence, call `calculate_vehicle_risk` to produce the final assessment.
"""

# ---------------------------------------------------------------------------
# Full state (input + runtime + output)
# ---------------------------------------------------------------------------


class VehicleIntelligenceState(TypedDict):
    vehicle_registration: str
    customer_id: str
    policy_number: str

    messages: Annotated[list, operator.add]

    vehicle_verified: bool
    registration_valid: bool
    policy_vehicle_match: bool
    owner_matches: bool
    vehicle_age: int
    market_value: float
    estimated_original_value: float
    depreciation_percentage: float
    previous_claims: int
    previous_accidents: int
    previous_owners: int
    writeoff_history: str
    outstanding_financing: str
    commercial_usage: bool
    high_risk_model: bool
    blacklisted: bool
    stolen: bool
    vehicle_risk_score: int
    vehicle_risk_level: str
    recommendation: str
    findings: list[str]
    evidence: list[dict]
    confidence: float
    summary: str
    make: str
    model: str
    manufacture_year: int


# ---------------------------------------------------------------------------
# Tools list + model + tool map
# ---------------------------------------------------------------------------

_vehicle_tools = [
    validate_registration,
    lookup_vehicle,
    lookup_vehicle_owner,
    lookup_vehicle_policy,
    lookup_vehicle_theft_registry,
    lookup_vehicle_financing,
    lookup_vehicle_claim_history,
    lookup_vehicle_accident_history,
    lookup_vehicle_writeoff_history,
    lookup_vehicle_blacklist,
    lookup_vehicle_ownership_history,
    lookup_vehicle_usage,
    lookup_high_risk_models,
    calculate_vehicle_age,
    calculate_vehicle_depreciation,
    calculate_vehicle_risk,
]

_vehicle_tool_map = {t.name: t for t in _vehicle_tools}


# ---------------------------------------------------------------------------
# Node: initialize
# ---------------------------------------------------------------------------


def initialize(state: VehicleIntelligenceState) -> dict:
    instruction = (
        f"Conduct a full vehicle investigation for registration **{state['vehicle_registration']}** "
        f"submitted by customer **{state['customer_id']}** under policy **{state['policy_number']}**.\n\n"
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


def agent(state: VehicleIntelligenceState) -> dict:
    """Call the LLM with the current messages and return its response."""

    response = invoke_with_fallback(
        state["messages"], default_provider="gemini", tools=_vehicle_tools,
    )
    return {"messages": [response] if response is not None else []}


# ---------------------------------------------------------------------------
# Router: continue to tools or finish
# ---------------------------------------------------------------------------


def should_continue(state: VehicleIntelligenceState) -> Literal["continue", "END"]:
    return "continue" if should_run_tools(state["messages"]) else "END"


# ---------------------------------------------------------------------------
# Node: parse_results
# ---------------------------------------------------------------------------


def _extract_tool_data(messages: list) -> dict:
    """Walk all tool messages and extract structured data from each."""
    data = {
        "vehicle_found": False,
        "registration_valid": False,
        "policy_match": False,
        "owner_verified": False,
        "vin_present": False,
        "history_available": False,
        "accident_history": False,
        "claims_history": False,
        "market_value_available": False,
        "financing_verified": False,
        "stolen": False,
        "blacklisted": False,
        "owner_matches": True,
        "writeoff_history": "NONE",
        "commercial_usage": False,
        "high_risk_model": False,
        "outstanding_financing": "NONE",
        "previous_claims": 0,
        "previous_accidents": 0,
        "previous_owners": 0,
        "recent_transfer": False,
        "frequent_transfers": False,
        "make": "",
        "model": "",
        "manufacture_year": 0,
        "market_value": 0.0,
        "estimated_original_value": 0.0,
        "depreciation_percentage": 0.0,
        "vehicle_age": 0,
        "vin": "",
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

        # --- validate_registration ---
        if tool_name == "validate_registration":
            data["registration_valid"] = content.get("valid", False)

        # --- lookup_vehicle ---
        elif tool_name == "lookup_vehicle" and content.get("found"):
            data["vehicle_found"] = True
            data["make"] = content.get("make", "")
            data["model"] = content.get("model", "")
            data["manufacture_year"] = content.get("manufacture_year", 0)
            data["market_value"] = float(content.get("current_market_value", 0))
            data["vin"] = content.get("vin", "")
            if content.get("vin"):
                data["vin_present"] = True
            if float(content.get("current_market_value", 0)) > 0:
                data["market_value_available"] = True

        # --- lookup_vehicle_owner ---
        elif tool_name == "lookup_vehicle_owner" and content.get("found"):
            data["owner_verified"] = True
        elif tool_name == "lookup_vehicle_owner":
            pass

        # --- lookup_vehicle_policy ---
        elif tool_name == "lookup_vehicle_policy":
            data["policy_match"] = content.get("on_policy", False)

        # --- lookup_vehicle_claim_history ---
        elif tool_name == "lookup_vehicle_claim_history":
            count = content.get("claim_count", 0)
            data["previous_claims"] = count
            if count > 0:
                data["claims_history"] = True

        # --- lookup_vehicle_accident_history ---
        elif tool_name == "lookup_vehicle_accident_history":
            count = content.get("accident_count", 0)
            data["previous_accidents"] = count
            if count > 0:
                data["accident_history"] = True

        # --- lookup_vehicle_writeoff_history ---
        elif tool_name == "lookup_vehicle_writeoff_history":
            if content.get("has_writeoff"):
                data["writeoff_history"] = content.get("writeoff_type", "WRITE_OFF")

        # --- lookup_vehicle_financing ---
        elif tool_name == "lookup_vehicle_financing":
            if content.get("has_financing"):
                data["outstanding_financing"] = content.get("financing_type", "LOAN")
                data["financing_verified"] = True

        # --- lookup_vehicle_ownership_history ---
        elif tool_name == "lookup_vehicle_ownership_history":
            data["previous_owners"] = content.get("number_of_owners", 0)
            data["recent_transfer"] = content.get("recent_transfer", False)
            data["frequent_transfers"] = content.get("frequent_transfers", False)
            if content.get("number_of_owners", 0) > 0:
                data["history_available"] = True

        # --- lookup_vehicle_usage ---
        elif tool_name == "lookup_vehicle_usage":
            usage = content.get("usage_type", "Unknown")
            data["commercial_usage"] = usage.lower() in (
                "commercial", "taxi", "ride hailing", "delivery"
            )

        # --- lookup_vehicle_theft_registry ---
        elif tool_name == "lookup_vehicle_theft_registry":
            data["stolen"] = content.get("reported_stolen", False)

        # --- lookup_vehicle_blacklist ---
        elif tool_name == "lookup_vehicle_blacklist":
            data["blacklisted"] = content.get("blacklisted", False)

        # --- lookup_high_risk_models ---
        elif tool_name == "lookup_high_risk_models":
            data["high_risk_model"] = content.get("high_risk", False)

        # --- calculate_vehicle_age ---
        elif tool_name == "calculate_vehicle_age":
            data["vehicle_age"] = content.get("vehicle_age", 0)

        # --- calculate_vehicle_depreciation ---
        elif tool_name == "calculate_vehicle_depreciation":
            if content.get("found"):
                data["estimated_original_value"] = float(content.get("estimated_original_value", 0))
                data["market_value"] = float(content.get("current_value", data["market_value"]))
                data["depreciation_percentage"] = float(content.get("depreciation_percentage", 0))

    return data


def parse_output(state: VehicleIntelligenceState) -> dict:
    messages = matching_evidence_messages(state.get("messages", []), {"registration_number": state.get("vehicle_registration"), "policy_number": state.get("policy_number")})
    customer_id = state.get("customer_id", "")

    # 1. Extract all deterministic data from tool messages
    data = _extract_tool_data(messages)

    # 2. Determine owner match by checking lookup_vehicle owner_id vs customer_id
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and msg.name == "lookup_vehicle":
            try:
                content = json.loads(msg.content)
                if content.get("found"):
                    data["owner_matches"] = str(content.get("owner_id", "")) == str(customer_id)
            except (json.JSONDecodeError, TypeError):
                pass
            break

    # 3. Compute risk score, level, recommendation
    risk_result = compute_risk_score(data)

    # 4. Build findings and evidence
    findings, evidence = build_findings_and_evidence(data)

    # Merge with risk-specific findings/evidence
    for f in risk_result.get("findings", []):
        if f not in findings:
            findings.append(f)
    for e in risk_result.get("evidence", []):
        if e not in evidence:
            evidence.append(e)

    # 5. Compute deterministic confidence
    conf_data = {**data, "owner_verified": data["owner_matches"]}
    confidence = compute_confidence(conf_data)

    # 6. Build a concise context for the summary LLM call
    lines = [f"Vehicle Investigation Summary for {state.get('vehicle_registration', 'Unknown')}"]
    lines.append("")
    if data.get("make"):
        lines.append(f"Vehicle: {data['make']} {data['model']} ({data.get('manufacture_year', 'Unknown')})")
    lines.append(f"Registration valid: {data['registration_valid']}")
    lines.append(f"Policy match: {data['policy_match']}")
    lines.append(f"Owner matches claimant: {data['owner_matches']}")
    lines.append(f"Vehicle age: {data['vehicle_age']} years")
    lines.append(f"Market value: KSh {data['market_value']:,.0f}" if data.get('market_value') else "Market value: N/A")
    lines.append(f"Previous claims: {data['previous_claims']}")
    lines.append(f"Previous accidents: {data['previous_accidents']}")
    lines.append(f"Previous owners: {data['previous_owners']}")
    lines.append(f"Write-off history: {data['writeoff_history']}")
    lines.append(f"Outstanding financing: {data['outstanding_financing']}")
    lines.append(f"Commercial usage: {data['commercial_usage']}")
    lines.append(f"High-risk model: {data['high_risk_model']}")
    lines.append(f"Blacklisted: {data['blacklisted']}")
    lines.append(f"Stolen: {data['stolen']}")
    lines.append(f"")
    lines.append(f"Risk Score: {risk_result['risk_score']} / 100")
    lines.append(f"Risk Level: {risk_result['risk_level']}")
    lines.append(f"Recommendation: {risk_result['recommendation']}")
    lines.append(f"")
    lines.append("Provide a concise professional investigation summary (2-3 sentences).")

    summary_prompt = "\n".join(lines)

    summary_text = summarize_with_fallback(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=summary_prompt)],
    )

    if not summary_text or not summary_text.strip():
        summary_text = f"Vehicle investigation complete. Recommendation: {risk_result['recommendation']}."


    registration = state.get("vehicle_registration", "")
    gaps = missing_tool_evidence(messages, [
        ("vehicle register lookup", "lookup_vehicle", {"found": True, "registration_number": registration}),
        ("vehicle-to-policy link", "lookup_vehicle_policy", {
            "registration_number": registration, "policy_number": state.get("policy_number", ""),
        }),
        ("theft-register check", "lookup_vehicle_theft_registry", {"registration_number": registration}),
    ])

    result = {
        "vehicle_verified": data["vehicle_found"],
        "registration_valid": data["registration_valid"],
        "policy_vehicle_match": data["policy_match"],
        "owner_matches": data["owner_matches"],
        "vehicle_age": data["vehicle_age"],
        "market_value": data["market_value"],
        "estimated_original_value": data["estimated_original_value"],
        "depreciation_percentage": data["depreciation_percentage"],
        "previous_claims": data["previous_claims"],
        "previous_accidents": data["previous_accidents"],
        "previous_owners": data["previous_owners"],
        "writeoff_history": data["writeoff_history"],
        "outstanding_financing": data["outstanding_financing"],
        "commercial_usage": data["commercial_usage"],
        "high_risk_model": data["high_risk_model"],
        "blacklisted": data["blacklisted"],
        "stolen": data["stolen"],
        "vehicle_risk_score": risk_result["risk_score"],
        "vehicle_risk_level": risk_result["risk_level"],
        "recommendation": risk_result["recommendation"],
        "findings": findings,
        "evidence": evidence,
        "confidence": confidence,
        "summary": summary_text,
        "make": data["make"],
        "model": data["model"],
        "manufacture_year": data["manufacture_year"],
    }
    return require_evidence(result, "vehicle", gaps, messages, {"registration_number": state.get("vehicle_registration", "")})


# ---------------------------------------------------------------------------
# Build sub-graph
# ---------------------------------------------------------------------------

builder = StateGraph(
    VehicleIntelligenceState,
    output_schema=VehicleOutputState,
)

tool_nodes = ToolNode(tools=_vehicle_tools)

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

compiled_vehicle_intelligence = builder.compile()
compiled_vehicle_intelligence.default_recursion_limit = 50
