import json
import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from graph.llm import llm, model_fallbacks
from graph.communication.state import CommunicationOutputState
from graph.communication.tools import generate_email, generate_sms
from graph.communication.risk import build_communication_plan

from graph.logging import logger

SYSTEM_PROMPT = """\
You are a customer communication specialist for a motor insurance company.
Your role is to generate appropriate notifications for claimants based on the claim assessment outcome.

You will receive the claim details and recommendation. Your tasks:

1. **Determine communication channels** — Based on the recommendation category, decide which channels to use (email, SMS, or both). Rejected claims get both email and SMS. Manual review gets email only. Approved claims get both email and SMS.

2. **Generate email** — If email is required, call `generate_email` with:
   - recommendation_category: the category string (AUTO_APPROVE, CONDITIONAL_APPROVE, MANUAL_REVIEW, or REJECT)
   - customer_name: the claimant's full name
   - claim_id: the claim reference number
   - settlement_amount: the settlement amount as a number
   - conditions: formatted as a comma-separated string of conditions
   - actions: formatted as a comma-separated string of action items
   - rationale: the rationale text for the outcome

3. **Generate SMS** — If SMS is required, call `generate_sms` with:
   - recommendation_category: the category string
   - claim_id: the claim reference number
   - settlement_amount: the settlement amount as a number

Do not skip any step. Do not assume any information — rely exclusively on the provided inputs and tool outputs.
"""


class CustomerCommunicationState(TypedDict):
    customer_id: str
    claim_id: str
    customer_name: str
    customer_phone: str
    customer_email: str
    final_recommendation: str
    recommendation_category: str
    rationale: str
    settlement_amount: float
    conditions: list[str]
    actions: list[str]
    vehicle_registration: str

    messages: Annotated[list, operator.add]

    email_subject: str
    email_body: str
    sms_body: str
    send_email: bool
    send_sms: bool
    channels: list[str]
    summary: str


_communication_tools = [
    generate_email,
    generate_sms,
]

_communication_tool_map = {t.name: t for t in _communication_tools}


def initialize(state: CustomerCommunicationState) -> dict:
    conditions_str = "; ".join(state.get("conditions", []))
    actions_str = "; ".join(state.get("actions", []))

    instruction = (
        f"Generate customer notifications for claim **{state['claim_id']}** "
        f"submitted by **{state['customer_name']}** ({state['customer_id']}).\n\n"
        f"Recommendation: {state.get('final_recommendation', 'N/A')}\n"
        f"Category: {state.get('recommendation_category', 'N/A')}\n"
        f"Rationale: {state.get('rationale', 'N/A')}\n"
        f"Settlement Amount: KES {state.get('settlement_amount', 0):,.0f}\n"
        f"Conditions: {conditions_str}\n"
        f"Actions: {actions_str}\n"
        f"Vehicle: {state.get('vehicle_registration', 'N/A')}\n"
        f"Customer Email: {state.get('customer_email', 'N/A')}\n"
        f"Customer Phone: {state.get('customer_phone', 'N/A')}\n\n"
        f"Proceed step by step: determine channels, generate email if needed, generate SMS if needed."
    )
    return {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=instruction),
        ]
    }


def agent(state: CustomerCommunicationState) -> dict:
    response = ""
    for provider, models in model_fallbacks("gemini"):
        for model in models:
            try:
                _llm = llm(provider, model=model).bind_tools(_communication_tools)
                response = _llm.invoke(state["messages"])
                if response:
                    break
            except Exception as e:
                logger.warning("Failed to invoke model %s/%s: %s", provider, model, e)
        if response:
            break

    return {"messages": [response]}


def should_continue(state: CustomerCommunicationState) -> Literal["continue", "END"]:
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "continue"
    return "END"


def _extract_tool_outputs(messages: list) -> dict:
    result = {
        "email_subject": "",
        "email_body": "",
        "sms_body": "",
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

        if content.get("channel") == "email":
            result["email_subject"] = content.get("subject", "")
            result["email_body"] = content.get("body", "")
        elif content.get("channel") == "sms":
            result["sms_body"] = content.get("body", "")

    return result


def parse_output(state: CustomerCommunicationState) -> dict:
    category = state.get("recommendation_category", "AUTO_APPROVE")
    plan = build_communication_plan(category)

    tool_outputs = _extract_tool_outputs(state.get("messages", []))

    lines = [f"Customer Communication for {state.get('customer_name', 'Unknown')}"]
    lines.append(f"Claim: {state.get('claim_id', 'N/A')}")
    lines.append(f"Recommendation: {state.get('final_recommendation', 'N/A')}")
    lines.append(f"Channels: {', '.join(plan['channels'])}")
    if tool_outputs.get("email_subject"):
        lines.append(f"Email Subject: {tool_outputs['email_subject']}")
    if tool_outputs.get("sms_body"):
        lines.append(f"SMS Body: {tool_outputs['sms_body']}")
    lines.append("")
    lines.append("Provide a concise summary of the communication sent (1-2 sentences).")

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
        summary_text = f"Communication generated for claim {state.get('claim_id', 'N/A')} via {', '.join(plan['channels'])}."

    return {
        "email_subject": tool_outputs.get("email_subject", ""),
        "email_body": tool_outputs.get("email_body", ""),
        "sms_body": tool_outputs.get("sms_body", ""),
        "send_email": plan["send_email"],
        "send_sms": plan["send_sms"],
        "channels": plan["channels"],
        "summary": summary_text,
    }


builder = StateGraph(
    CustomerCommunicationState,
    output_schema=CommunicationOutputState,
)

tool_nodes = ToolNode(tools=_communication_tools)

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

compiled_customer_communication = builder.compile()
compiled_customer_communication.default_recursion_limit = 50
