import json
import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from graph.evidence import matching_evidence_messages, missing_tool_evidence, record_date, require_evidence, tool_result
from graph.investigation_limits import should_run_tools
from graph.llm import invoke_with_fallback, summarize_with_fallback
from graph.policy.state import PolicyOutputState
from graph.policy.tools import (
    lookup_policy,
    validate_policy_status,
    check_policy_coverage,
    check_policy_exclusions,
    check_policy_payment,
    check_claim_filing_date,
    check_policy_gap,
    calculate_policy_risk,
)
from graph.policy.risk import compute_risk_score, compute_confidence, build_findings_and_evidence


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a policy intelligence specialist for a motor insurance company.
Your role is to thoroughly investigate an insurance policy involved in a claim.

You must investigate the following areas systematically:

1. **Policy existence** — Look up the policy using `lookup_policy`.
2. **Policy status** — Check if the policy is Active, Lapsed, or Cancelled using `validate_policy_status`.
3. **Coverage** — Verify the vehicle is covered under the policy using `check_policy_coverage`.
4. **Exclusions** — Check what exclusions apply using `check_policy_exclusions`.
5. **Premium payment** — Verify premium was paid using `check_policy_payment`.
6. **Claim timing** — Check claim date against policy start using `check_claim_filing_date`.
7. **Coverage gap** — Check for gaps between policies using `check_policy_gap`.
8. **Final assessment** — After gathering all data, call `calculate_policy_risk` with ALL findings.

Follow this order. Do not skip steps.
Do not assume any information — rely exclusively on tool outputs.
When you have all the evidence, call `calculate_policy_risk` to produce the final assessment.
"""

# ---------------------------------------------------------------------------
# Full state (input + runtime + output)
# ---------------------------------------------------------------------------


class PolicyIntelligenceState(TypedDict):
    policy_number: str
    customer_id: str
    incident_date: str
    vehicle_registration: str

    messages: Annotated[list, operator.add]

    policy_found: bool
    policy_type: str
    policy_status: str
    insurance_company: str
    coverage_match: bool
    policy_active: bool
    premium_paid: bool
    premium_amount: float
    excess_amount: float
    active_exclusions: list[str]
    coverage_limits: dict
    policy_start_date: str
    policy_end_date: str
    claim_filing_date: str
    claim_near_start: bool
    coverage_gap: bool
    policy_risk_score: int
    policy_risk_level: str
    recommendation: str
    findings: list[str]
    evidence: list[dict]
    confidence: float
    summary: str


# ---------------------------------------------------------------------------
# Tools list + model + tool map
# ---------------------------------------------------------------------------

_policy_tools = [
    lookup_policy,
    validate_policy_status,
    check_policy_coverage,
    check_policy_exclusions,
    check_policy_payment,
    check_claim_filing_date,
    check_policy_gap,
    calculate_policy_risk,
]

_policy_tool_map = {t.name: t for t in _policy_tools}


# ---------------------------------------------------------------------------
# Node: initialize
# ---------------------------------------------------------------------------


def initialize(state: PolicyIntelligenceState) -> dict:
    instruction = (
        f"Conduct a full policy investigation for policy **{state['policy_number']}** "
        f"submitted by customer **{state['customer_id']}** "
        f"for vehicle **{state['vehicle_registration']}**.\n\n"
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


def agent(state: PolicyIntelligenceState) -> dict:
    """Call the LLM with the current messages and return its response."""

    response = invoke_with_fallback(
        state["messages"], default_provider="gemini", tools=_policy_tools,
    )
    return {"messages": [response] if response is not None else []}


# ---------------------------------------------------------------------------
# Router: continue to tools or finish
# ---------------------------------------------------------------------------


def should_continue(state: PolicyIntelligenceState) -> Literal["continue", "END"]:
    return "continue" if should_run_tools(state["messages"]) else "END"


# ---------------------------------------------------------------------------
# Node: parse_results
# ---------------------------------------------------------------------------


def _extract_tool_data(messages: list) -> dict:
    """Walk all tool messages and extract structured data from each."""
    data = {
        "policy_found": False,
        "policy_active": False,
        "coverage_match": False,
        "premium_paid": False,
        "status_verified": False,
        "coverage_limits_available": False,
        "exclusions_available": False,
        "claim_timing_verified": False,
        "excess_verified": False,
        "policy_type": "",
        "policy_status": "",
        "insurance_company": "",
        "premium_amount": 0.0,
        "excess_amount": 0.0,
        "active_exclusions": [],
        "coverage_limits": {},
        "policy_start_date": "",
        "policy_end_date": "",
        "claim_filing_date": "",
        "claim_near_start": False,
        "coverage_gap": False,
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

        # --- lookup_policy ---
        if tool_name == "lookup_policy" and content.get("found"):
            data["policy_found"] = True
            data["policy_type"] = content.get("policy_type", "")
            data["policy_status"] = content.get("status", "")
            data["insurance_company"] = content.get("insurance_company", "")
            data["premium_amount"] = float(content.get("premium_amount", 0))
            data["excess_amount"] = float(content.get("excess_amount", 0))
            data["active_exclusions"] = content.get("exclusions", [])
            data["coverage_limits"] = content.get("coverage_limits", {})
            data["policy_start_date"] = content.get("start_date", "")
            data["policy_end_date"] = content.get("end_date", "")
            if content.get("exclusions"):
                data["exclusions_available"] = True
            if content.get("coverage_limits"):
                data["coverage_limits_available"] = True
            if content.get("excess_amount") is not None:
                data["excess_verified"] = True

        # --- validate_policy_status ---
        elif tool_name == "validate_policy_status" and content.get("found", True):
            data["status_verified"] = True
            data["policy_status"] = content.get("status", data["policy_status"])
            data["policy_active"] = content.get("status") == "Active"

        # --- check_policy_coverage ---
        elif tool_name == "check_policy_coverage":
            data["coverage_match"] = content.get("coverage_match", False)

        # --- check_policy_exclusions ---
        elif tool_name == "check_policy_exclusions":
            exclusions = content.get("exclusions", [])
            if exclusions:
                data["active_exclusions"] = exclusions
                data["exclusions_available"] = True

        # --- check_policy_payment ---
        elif tool_name == "check_policy_payment":
            data["premium_paid"] = content.get("premium_paid", False)

        # --- check_claim_filing_date ---
        elif tool_name == "check_claim_filing_date":
            data["claim_timing_verified"] = True
            data["claim_filing_date"] = content.get("claim_date", "")
            data["claim_near_start"] = content.get("near_start", False)

        # --- check_policy_gap ---
        elif tool_name == "check_policy_gap":
            data["coverage_gap"] = content.get("has_gap", False)

    return data


def parse_output(state: PolicyIntelligenceState) -> dict:
    messages = matching_evidence_messages(state.get("messages", []), {"policy_number": state.get("policy_number")})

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
    conf_data = {**data, "status_verified": data.get("status_verified", False)}
    confidence = compute_confidence(conf_data)

    # 5. Build a concise context for the summary LLM call
    lines = [f"Policy Investigation Summary for {state.get('policy_number', 'Unknown')}"]
    lines.append("")
    lines.append(f"Policy found: {data['policy_found']}")
    lines.append(f"Policy type: {data['policy_type']}")
    lines.append(f"Policy status: {data['policy_status']}")
    lines.append(f"Insurance company: {data['insurance_company']}")
    lines.append(f"Vehicle covered: {data['coverage_match']}")
    lines.append(f"Premium paid: {data['premium_paid']}")
    lines.append(f"Premium amount: KSh {data['premium_amount']:,.0f}" if data.get('premium_amount') else "Premium amount: N/A")
    lines.append(f"Excess amount: KSh {data['excess_amount']:,.0f}" if data.get('excess_amount') else "Excess amount: N/A")
    lines.append(f"Active exclusions: {', '.join(data['active_exclusions']) if data['active_exclusions'] else 'None'}")
    lines.append(f"Policy start: {data['policy_start_date']}")
    lines.append(f"Policy end: {data['policy_end_date']}")
    lines.append(f"Claim near start: {data['claim_near_start']}")
    lines.append(f"Coverage gap: {data['coverage_gap']}")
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
        summary_text = f"Policy investigation complete. Recommendation: {risk_result['recommendation']}."

    policy = {"policy_number": state.get("policy_number", "")}
    gaps = missing_tool_evidence(messages, [
        ("vehicle-to-policy coverage check", "check_policy_coverage", {
            **policy, "vehicle_registration": state.get("vehicle_registration", ""),
        }),
        ("premium record check", "check_policy_payment", policy),
    ])
    record = tool_result(messages, "lookup_policy", {"found": True, **policy})
    if record is None:
        gaps.append("policy register lookup")
    else:
        if record.get("policy_holder_id") != state.get("customer_id"):
            gaps.append("policyholder differs from claimant; verify authority to claim")
        start, end = record_date(record.get("start_date")), record_date(record.get("end_date"))
        loss = record_date(state.get("incident_date"))
        if start is None or end is None or loss is None or start > end:
            gaps.append("policy period or loss date is unavailable")
        elif not start <= loss <= end:
            gaps.append(f"loss date {loss} falls outside the policy term {start} to {end}")

    result = {
        "policy_found": data["policy_found"],
        "policy_type": data["policy_type"],
        "policy_status": data["policy_status"],
        "insurance_company": data["insurance_company"],
        "coverage_match": data["coverage_match"],
        "policy_active": data.get("policy_status", "") == "Active",
        "premium_paid": data["premium_paid"],
        "premium_amount": data["premium_amount"],
        "excess_amount": data["excess_amount"],
        "active_exclusions": data["active_exclusions"],
        "coverage_limits": data["coverage_limits"],
        "policy_start_date": data["policy_start_date"],
        "policy_end_date": data["policy_end_date"],
        "claim_filing_date": data["claim_filing_date"],
        "claim_near_start": data["claim_near_start"],
        "coverage_gap": data["coverage_gap"],
        "policy_risk_score": risk_result["risk_score"],
        "policy_risk_level": risk_result["risk_level"],
        "recommendation": risk_result["recommendation"],
        "findings": findings,
        "evidence": evidence,
        "confidence": confidence,
        "summary": summary_text,
    }
    return require_evidence(result, "policy", gaps, messages, {"policy_number": state.get("policy_number", "")})


# ---------------------------------------------------------------------------
# Build sub-graph
# ---------------------------------------------------------------------------

builder = StateGraph(
    PolicyIntelligenceState,
    output_schema=PolicyOutputState,
)

tool_nodes = ToolNode(tools=_policy_tools)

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

compiled_policy_intelligence = builder.compile()
compiled_policy_intelligence.default_recursion_limit = 50
