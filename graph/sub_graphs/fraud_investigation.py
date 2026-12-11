import json
import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from graph.llm import llm, model_fallbacks
from graph.fraud.state import FraudOutputState
from graph.fraud.tools import (
    check_entity_blacklist,
    evaluate_fraud_rules,
    cross_reference_claim,
    check_fraud_patterns,
    calculate_fraud_risk,
)
from graph.fraud.risk import compute_risk_score, compute_confidence, build_findings_and_evidence

from graph.logging import logger

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a professional fraud investigation specialist for a motor insurance company.
Your role is to conduct a thorough fraud investigation of an insurance claim.

You must investigate the following areas systematically:

1. **Entity blacklist check** — Check whether the customer, vehicle, or garage is on the fraud blacklist using `check_entity_blacklist`.
2. **Fraud rule evaluation** — Evaluate all fraud rules against the claim context using `evaluate_fraud_rules`.
3. **Claim cross-reference** — Cross-reference the claim amount against the vehicle's market value using `cross_reference_claim`.
4. **Fraud pattern check** — Check the vehicle for known fraud patterns using `check_fraud_patterns`.
5. **Final risk assessment** — After gathering all evidence, call `calculate_fraud_risk` with ALL findings to obtain the risk score, risk level, and recommendation.

Important: Check blacklist for the customer (entity_type="Customer"), the vehicle (entity_type="Vehicle"), and the garage (entity_type="Garage") separately.
For garages, use the garage ID if known, otherwise skip.

Follow this order. Do not skip steps.
Do not assume any information — rely exclusively on tool outputs.
When you have all the evidence, call `calculate_fraud_risk` to produce the final assessment.
"""

# ---------------------------------------------------------------------------
# Full state (input + runtime + output)
# ---------------------------------------------------------------------------


class FraudInvestigationState(TypedDict):
    customer_id: str
    vehicle_registration: str
    policy_number: str
    claim_amount: float
    market_value: float

    messages: Annotated[list, operator.add]

    entity_blacklisted: bool
    blacklist_reason: str
    fraud_cases_found: list[dict]
    applicable_rules: list[dict]
    risk_rule_matches: list[str]
    total_rule_weight: int
    fraud_risk_score: int
    fraud_risk_level: str
    recommendation: str
    findings: list[str]
    evidence: list[dict]
    confidence: float
    summary: str


# ---------------------------------------------------------------------------
# Tools list + model + tool map
# ---------------------------------------------------------------------------

_fraud_tools = [
    check_entity_blacklist,
    evaluate_fraud_rules,
    cross_reference_claim,
    check_fraud_patterns,
    calculate_fraud_risk,
]

_fraud_tool_map = {t.name: t for t in _fraud_tools}


# ---------------------------------------------------------------------------
# Node: initialize
# ---------------------------------------------------------------------------


def initialize(state: FraudInvestigationState) -> dict:
    instruction = (
        f"Conduct a full fraud investigation for claim submitted by customer **{state['customer_id']}** "
        f"for vehicle **{state['vehicle_registration']}** under policy **{state['policy_number']}**. "
        f"Claim amount: KSh {state.get('claim_amount', 0):,.0f}. "
        f"Market value: KSh {state.get('market_value', 0):,.0f}.\n\n"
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


def agent(state: FraudInvestigationState) -> dict:
    """Call the LLM with the current messages and return its response."""

    response = ""
    for provider, models in model_fallbacks("gemini"):
        for model in models:
            try:
                _llm = llm(provider, model=model).bind_tools(_fraud_tools)
                response = _llm.invoke(state["messages"])
                if response:
                    break
            except Exception as e:
                logger.warning("Failed to invoke agent with model %s/%s: %s", provider, model, e)

        if response:
            break

    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Router: continue to tools or finish
# ---------------------------------------------------------------------------


def should_continue(state: FraudInvestigationState) -> Literal["tools", "parse_output"]:
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "continue"
    return "END"


# ---------------------------------------------------------------------------
# Node: parse_results
# ---------------------------------------------------------------------------


def _extract_tool_data(messages: list) -> dict:
    """Walk all tool messages and extract structured data from each."""
    data = {
        "blacklist_checked": False,
        "rules_evaluated": False,
        "claim_cross_referenced": False,
        "fraud_patterns_checked": False,
        "customer_history_reviewed": False,
        "vehicle_history_reviewed": False,
        "garage_history_reviewed": False,
        "entity_blacklisted": False,
        "blacklist_reason": "",
        "fraud_cases_found": [],
        "applicable_rules": [],
        "risk_rule_matches": [],
        "matching_rules_count": 0,
        "total_rule_weight": 0,
        "claim_amount_anomaly": False,
        "prior_fraud_cases": 0,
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

        if tool_name == "check_entity_blacklist":
            data["blacklist_checked"] = True
            if content.get("blacklisted"):
                data["entity_blacklisted"] = True
                data["blacklist_reason"] = content.get("reason", "")
                data["garage_history_reviewed"] = True

        elif tool_name == "evaluate_fraud_rules":
            data["rules_evaluated"] = True
            data["matching_rules_count"] = content.get("matching_rules_count", 0)
            data["total_rule_weight"] = content.get("total_rule_weight", 0)
            data["applicable_rules"] = content.get("matching_rules", [])
            for r in data["applicable_rules"]:
                data["risk_rule_matches"].append(
                    f"Rule {r.get('rule_id', '')}: {r.get('name', '')} ({r.get('severity', '')})"
                )

        elif tool_name == "cross_reference_claim":
            data["claim_cross_referenced"] = True
            data["claim_amount_anomaly"] = content.get("anomaly_detected", False)

        elif tool_name == "check_fraud_patterns":
            data["fraud_patterns_checked"] = True
            fraud_cases = content.get("fraud_cases", [])
            if fraud_cases:
                data["fraud_cases_found"] = fraud_cases
                confirmed = [c for c in fraud_cases if c.get("status") == "Confirmed"]
                data["prior_fraud_cases"] = len(confirmed)
                data["vehicle_history_reviewed"] = True

        elif tool_name == "calculate_fraud_risk":
            pass  # Handled in risk computation

    return data


def parse_output(state: FraudInvestigationState) -> dict:
    messages = state.get("messages", [])

    # 1. Extract all deterministic data from tool messages
    data = _extract_tool_data(messages)

    # 2. Compute risk score, level, recommendation
    risk_data = {
        "entity_blacklisted": data["entity_blacklisted"],
        "matching_rules_count": data["matching_rules_count"],
        "total_rule_weight": data["total_rule_weight"],
        "claim_amount_anomaly": data["claim_amount_anomaly"],
        "prior_fraud_cases": data["prior_fraud_cases"],
    }
    risk_result = compute_risk_score(risk_data)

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
    confidence = compute_confidence(data)

    # 5. Build a concise context for the summary LLM call
    lines = [f"Fraud Investigation Summary for {state.get('customer_id', 'Unknown')} / {state.get('vehicle_registration', 'Unknown')}"]
    lines.append("")
    lines.append(f"Entity blacklisted: {data['entity_blacklisted']}")
    if data.get("blacklist_reason"):
        lines.append(f"Blacklist reason: {data['blacklist_reason']}")
    lines.append(f"Fraud cases found: {len(data['fraud_cases_found'])}")
    lines.append(f"Matching rules: {data['matching_rules_count']}")
    lines.append(f"Total rule weight: {data['total_rule_weight']}")
    lines.append(f"Claim amount anomaly: {data['claim_amount_anomaly']}")
    lines.append(f"Prior confirmed fraud cases: {data['prior_fraud_cases']}")
    lines.append("")
    lines.append(f"Risk Score: {risk_result['risk_score']} / 100")
    lines.append(f"Risk Level: {risk_result['risk_level']}")
    lines.append(f"Recommendation: {risk_result['recommendation']}")
    lines.append("")
    lines.append("Provide a concise professional fraud investigation summary (2-3 sentences).")

    summary_prompt = "\n".join(lines)

    summary_text = ""
    for provider, models in model_fallbacks("groq"):
        for model in models:
            try:
                _llm = llm(provider, model=model)
                result = _llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=summary_prompt)])
                summary_text = result.content
                if summary_text and summary_text.strip():
                    break
            except Exception as e:
                logger.warning("Failed to write summary with model %s/%s: %s", provider, model, e)
        if summary_text and summary_text.strip():
            break

    if not summary_text or not summary_text.strip():
        summary_text = f"Fraud investigation complete. Recommendation: {risk_result['recommendation']}."

    return {
        "entity_blacklisted": data["entity_blacklisted"],
        "blacklist_reason": data.get("blacklist_reason", ""),
        "fraud_cases_found": data["fraud_cases_found"],
        "applicable_rules": data["applicable_rules"],
        "risk_rule_matches": data["risk_rule_matches"],
        "total_rule_weight": data["total_rule_weight"],
        "fraud_risk_score": risk_result["risk_score"],
        "fraud_risk_level": risk_result["risk_level"],
        "recommendation": risk_result["recommendation"],
        "findings": findings,
        "evidence": evidence,
        "confidence": confidence,
        "summary": summary_text,
    }


# ---------------------------------------------------------------------------
# Build sub-graph
# ---------------------------------------------------------------------------

builder = StateGraph(
    FraudInvestigationState,
    output_schema=FraudOutputState,
)

tool_nodes = ToolNode(tools=_fraud_tools)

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

compiled_fraud_investigation = builder.compile()
compiled_fraud_investigation.default_recursion_limit = 50
