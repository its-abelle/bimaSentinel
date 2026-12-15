import operator
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END

from graph.aggregator.state import AggregatorOutputState
from graph.aggregator.risk import aggregate_risk
from graph.evidence import incomplete_domains


class RiskAssessmentState(TypedDict):
    # Input keys from all sub-agents
    vehicle_risk_score: int
    vehicle_risk_level: str
    policy_risk_score: int
    policy_risk_level: str
    customer_risk_score: int
    customer_risk_level: str
    document_risk_score: int
    document_risk_level: str
    police_risk_score: int
    police_risk_level: str
    damage_risk_score: int
    damage_risk_level: str
    fraud_risk_score: int
    fraud_risk_level: str

    # Runtime
    messages: Annotated[list, operator.add]

    # Output keys
    overall_risk_score: int
    overall_risk_level: str
    recommendation: str
    override_reason: str
    confidence: float
    breakdown: dict
    findings: list[str]
    evidence: list[dict]
    summary: str


def initialize(state: RiskAssessmentState) -> dict:
    input_data = {
        k: state[k]
        for k in [
            "vehicle_risk_score", "vehicle_risk_level",
            "policy_risk_score", "policy_risk_level",
            "customer_risk_score", "customer_risk_level",
            "document_risk_score", "document_risk_level",
            "police_risk_score", "police_risk_level",
            "damage_risk_score", "damage_risk_level",
            "fraud_risk_score", "fraud_risk_level",
        ]
        if k in state
    }
    input_data["incomplete_domains"] = incomplete_domains(state.get("evidence", []))
    result = aggregate_risk(input_data)
    return {"messages": [], **result}


builder = StateGraph(RiskAssessmentState, output_schema=AggregatorOutputState)
builder.add_node("initialize", initialize)
builder.add_edge(START, "initialize")
builder.add_edge("initialize", END)

compiled_risk_assessment = builder.compile()
