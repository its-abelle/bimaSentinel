import json
import operator
from datetime import datetime
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from graph.llm import llm, model_fallbacks
from graph.customer.state import CustomerOutputState
from graph.customer.tools import (
    lookup_customer,
    check_license_validity,
    check_customer_claims,
    check_payment_history,
    check_fraud_flag,
    check_kyc_status,
    calculate_customer_risk,
)
from graph.customer.risk import compute_risk_score, compute_confidence, build_findings_and_evidence

from graph.logging import logger

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a customer history investigation specialist for a motor insurance company.
Your role is to conduct a thorough investigation of a customer involved in an insurance claim.

You must investigate the following areas systematically:

1. **Customer identity** — Look up the customer profile using `lookup_customer`.
2. **KYC status** — Verify KYC completion using `check_kyc_status`.
3. **License validity** — Check if the customer's driving license is valid using `check_license_validity`.
4. **Claims history** — Review the customer's previous claims using `check_customer_claims`.
5. **Payment history** — Check payment reliability using `check_payment_history`.
6. **Fraud flags** — Check for any fraud flags using `check_fraud_flag`.
7. **Final assessment** — After gathering all evidence, call `calculate_customer_risk` with ALL findings to obtain the risk score, risk level, and recommendation.

Follow this order. Do not skip steps.
Do not assume any information — rely exclusively on tool outputs.
When you have all the evidence, call `calculate_customer_risk` to produce the final assessment.
"""

# ---------------------------------------------------------------------------
# Full state (input + runtime + output)
# ---------------------------------------------------------------------------


class CustomerHistoryState(TypedDict):
    customer_id: str

    messages: Annotated[list, operator.add]

    customer_found: bool
    full_name: str
    id_number: str
    phone: str
    email: str
    occupation: str
    customer_since: str
    kyc_verified: bool
    license_valid: bool
    license_class: str
    license_expiry_date: str
    claim_count_total: int
    claim_frequency: str
    has_fraud_flag: bool
    fraud_flag_reason: str
    payment_defaults: int
    payment_history: str
    total_premium_paid: float
    customer_risk_score: int
    customer_risk_level: str
    recommendation: str
    findings: list[str]
    evidence: list[dict]
    confidence: float
    summary: str


# ---------------------------------------------------------------------------
# Tools list + model + tool map
# ---------------------------------------------------------------------------

_customer_tools = [
    lookup_customer,
    check_kyc_status,
    check_license_validity,
    check_customer_claims,
    check_payment_history,
    check_fraud_flag,
    calculate_customer_risk,
]

_customer_tool_map = {t.name: t for t in _customer_tools}


# ---------------------------------------------------------------------------
# Node: initialize
# ---------------------------------------------------------------------------


def initialize(state: CustomerHistoryState) -> dict:
    instruction = (
        f"Conduct a full customer history investigation for customer **{state['customer_id']}**.\n\n"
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


def agent(state: CustomerHistoryState) -> dict:
    """Call the LLM with the current messages and return its response."""

    response = ""
    for provider, models in model_fallbacks("gemini"):
        for model in models:
            try:
                _llm = llm(provider, model=model).bind_tools(_customer_tools)
                response = _llm.invoke(state["messages"])
                if response:
                    break
            except Exception as e:
                logger.warning("Failed to invoke LLM with model %s/%s: %s", provider, model, e)

        if response:
            break

    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Router: continue to tools or finish
# ---------------------------------------------------------------------------


def should_continue(state: CustomerHistoryState) -> Literal["tools", "parse_output"]:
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
        "customer_found": False,
        "kyc_verified": None,
        "license_checked": False,
        "claims_history_available": False,
        "payment_history_available": False,
        "fraud_check_performed": False,
        "customer_tenure_known": False,
        "occupation_known": False,
        "contact_info_verified": False,
        "id_verified": False,
        "license_valid": False,
        "license_class": "",
        "license_expiry_date": "",
        "claim_count_total": 0,
        "claim_frequency": "None",
        "has_fraud_flag": False,
        "fraud_flag_reason": "",
        "payment_defaults": 0,
        "payment_history": "Good",
        "full_name": "",
        "id_number": "",
        "phone": "",
        "email": "",
        "occupation": "",
        "customer_since": "",
        "total_premium_paid": 0.0,
        "customer_tenure_days": 365,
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

        # --- lookup_customer ---
        if tool_name == "lookup_customer" and content.get("found"):
            data["customer_found"] = True
            data["full_name"] = content.get("full_name", "")
            data["id_number"] = content.get("id_number", "")
            data["phone"] = content.get("phone", "")
            data["email"] = content.get("email", "")
            data["occupation"] = content.get("occupation", "")
            data["customer_since"] = content.get("customer_since", "")
            data["total_premium_paid"] = float(content.get("total_premium_paid", 0))
            if content.get("occupation"):
                data["occupation_known"] = True
            if content.get("phone") or content.get("email"):
                data["contact_info_verified"] = True
            if content.get("id_number"):
                data["id_verified"] = True

            # Compute tenure in days
            since = content.get("customer_since", "")
            if since:
                try:
                    start = datetime.strptime(since, "%Y-%m-%d")
                    days = (datetime.now() - start).days
                    data["customer_tenure_days"] = max(1, days)
                    data["customer_tenure_known"] = True
                except (ValueError, KeyError):
                    pass

        # --- check_kyc_status ---
        elif tool_name == "check_kyc_status":
            data["kyc_verified"] = content.get("kyc_verified", False)

        # --- check_license_validity ---
        elif tool_name == "check_license_validity" and content.get("found", True):
            data["license_checked"] = True
            data["license_valid"] = content.get("valid", False)
            data["license_class"] = content.get("license_class", "")
            data["license_expiry_date"] = content.get("license_expiry_date", "")

        # --- check_customer_claims ---
        elif tool_name == "check_customer_claims":
            data["claims_history_available"] = True
            data["claim_count_total"] = content.get("claim_count_total", 0)
            data["claim_frequency"] = content.get("claim_frequency", "None")

        # --- check_payment_history ---
        elif tool_name == "check_payment_history":
            data["payment_history_available"] = True
            data["payment_defaults"] = content.get("payment_defaults", 0)
            data["payment_history"] = content.get("payment_history", "Good")

        # --- check_fraud_flag ---
        elif tool_name == "check_fraud_flag":
            data["fraud_check_performed"] = True
            data["has_fraud_flag"] = content.get("has_fraud_flag", False)
            data["fraud_flag_reason"] = content.get("fraud_flag_reason", "")

    return data


def parse_output(state: CustomerHistoryState) -> dict:
    messages = state.get("messages", [])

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
    conf_data = {**data, "customer_found": data.get("customer_found", False)}
    confidence = compute_confidence(conf_data)

    # 5. Build a concise context for the summary LLM call
    lines = [f"Customer History Investigation Summary for {state.get('customer_id', 'Unknown')}"]
    lines.append("")
    lines.append(f"Customer found: {data['customer_found']}")
    lines.append(f"Full name: {data['full_name']}")
    lines.append(f"ID number: {data['id_number']}")
    lines.append(f"Occupation: {data['occupation']}")
    lines.append(f"Customer since: {data['customer_since']}")
    lines.append(f"KYC verified: {data['kyc_verified']}")
    lines.append(f"License valid: {data['license_valid']}")
    lines.append(f"License class: {data['license_class']}")
    lines.append(f"License expiry: {data['license_expiry_date']}")
    lines.append(f"Total claims: {data['claim_count_total']}")
    lines.append(f"Claim frequency: {data['claim_frequency']}")
    lines.append(f"Fraud flag: {data['has_fraud_flag']}")
    if data.get("fraud_flag_reason"):
        lines.append(f"Fraud reason: {data['fraud_flag_reason']}")
    lines.append(f"Payment defaults: {data['payment_defaults']}")
    lines.append(f"Payment history: {data['payment_history']}")
    lines.append(f"Total premium paid: KSh {data['total_premium_paid']:,.0f}" if data.get('total_premium_paid') else "Total premium paid: N/A")
    lines.append(f"Customer tenure: {data['customer_tenure_days']} days")
    lines.append(f"")
    lines.append(f"Risk Score: {risk_result['risk_score']} / 100")
    lines.append(f"Risk Level: {risk_result['risk_level']}")
    lines.append(f"Recommendation: {risk_result['recommendation']}")
    lines.append(f"")
    lines.append("Provide a concise professional investigation summary (2-3 sentences).")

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
        summary_text = f"Customer history investigation complete. Recommendation: {risk_result['recommendation']}."

    return {
        "customer_found": data["customer_found"],
        "full_name": data["full_name"],
        "id_number": data["id_number"],
        "phone": data["phone"],
        "email": data["email"],
        "occupation": data["occupation"],
        "customer_since": data["customer_since"],
        "kyc_verified": data["kyc_verified"] if data["kyc_verified"] is not None else False,
        "license_valid": data["license_valid"],
        "license_class": data["license_class"],
        "license_expiry_date": data["license_expiry_date"],
        "claim_count_total": data["claim_count_total"],
        "claim_frequency": data["claim_frequency"],
        "has_fraud_flag": data["has_fraud_flag"],
        "fraud_flag_reason": data["fraud_flag_reason"],
        "payment_defaults": data["payment_defaults"],
        "payment_history": data["payment_history"],
        "total_premium_paid": data["total_premium_paid"],
        "customer_risk_score": risk_result["risk_score"],
        "customer_risk_level": risk_result["risk_level"],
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
    CustomerHistoryState,
    output_schema=CustomerOutputState,
)

tool_nodes = ToolNode(tools=_customer_tools)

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

compiled_customer_history = builder.compile()
compiled_customer_history.default_recursion_limit = 50
