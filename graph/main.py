"""BimaSentinel Main Orchestrator.

Independent checks begin together. Damage and fraud wait for the vehicle
valuation. Risk assessment waits for all seven checks before recommendation.
"""

import json
from typing import TypedDict, Annotated, Any
import operator

from langgraph.graph import StateGraph, START, END

from graph.sub_graphs.vehicle_intelligence import compiled_vehicle_intelligence
from graph.sub_graphs.policy_intelligence import compiled_policy_intelligence
from graph.sub_graphs.customer_history import compiled_customer_history
from graph.sub_graphs.document_intelligence import compiled_document_intelligence
from graph.sub_graphs.police_report_verification import compiled_police_report_verification
from graph.sub_graphs.damage_assessment import compiled_damage_assessment
from graph.sub_graphs.fraud_investigation import compiled_fraud_investigation
from graph.sub_graphs.risk_assessment import compiled_risk_assessment
from graph.sub_graphs.recommendation import compiled_recommendation
from graph.sub_graphs.customer_communication import compiled_customer_communication

# ---------------------------------------------------------------------------
# Full orchestrator state (covers all sub-graph inputs + outputs)
# ---------------------------------------------------------------------------


class MainState(TypedDict):
    # --- Inputs ---
    claim_id: str
    vehicle_registration: str
    customer_id: str
    policy_number: str
    documents_submitted: list
    police_report_number: str
    incident_date: str
    damage_description: str
    claim_amount: float
    customer_name: str
    customer_email: str
    customer_phone: str

    # --- Uploaded document paths (from backend storage) ---
    uploaded_document_paths: list[str]
    uploaded_document_types: list[str]

    # --- Accumulated across all sub-graphs ---
    findings: Annotated[list[str], operator.add]
    evidence: Annotated[list[dict], operator.add]

    # --- Vehicle output ---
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
    make: str
    model: str
    manufacture_year: int

    # --- Policy output ---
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

    # --- Customer output ---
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

    # --- Document output ---
    docs_submitted: int
    id_valid: bool
    police_abstract_valid: bool
    p50_form_valid: bool
    kra_pin_valid: bool
    driving_license_valid: bool
    claimant_name_consistent: bool
    all_docs_age_valid: bool
    expired_docs: list[str]
    missing_docs: list[str]
    field_inconsistencies: list[str]
    document_id_number: str
    document_risk_score: int
    document_risk_level: str

    # --- Police output ---
    report_found: bool
    report_valid: bool
    report_number: str
    incident_type: str
    report_date: str
    days_between_incident_and_report: int
    date_gap_acceptable: bool
    reporting_station: str
    station_valid: bool
    officer_name: str
    officer_badge: str
    officer_verified: bool
    report_matches_vehicle: bool
    report_matches_customer: bool
    police_risk_score: int
    police_risk_level: str
    police_report_findings_text: str

    # --- Damage output ---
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

    # --- Fraud output ---
    entity_blacklisted: bool
    blacklist_reason: str
    fraud_cases_found: list[dict]
    applicable_rules: list[dict]
    risk_rule_matches: list[str]
    total_rule_weight: int
    fraud_risk_score: int
    fraud_risk_level: str

    # --- Aggregator (risk_assessment) output ---
    overall_risk_score: int
    overall_risk_level: str
    override_reason: str
    breakdown: dict

    # --- Recommendation output ---
    final_recommendation: str
    recommendation_category: str
    rationale: str
    settlement_amount: float
    settlement_currency: str
    conditions: list[str]
    actions: list[str]

    # --- Communication output ---
    email_subject: str
    email_body: str
    sms_body: str
    send_email: bool
    send_sms: bool
    channels: list[str]


# ---------------------------------------------------------------------------
# Domain wrapper nodes
# ---------------------------------------------------------------------------


def run_vehicle(state: MainState) -> dict:
    return compiled_vehicle_intelligence.invoke(
        {
            "vehicle_registration": state["vehicle_registration"],
            "customer_id": state["customer_id"],
            "policy_number": state["policy_number"],
        },
        config={"recursion_limit": 50},
    )


def run_policy(state: MainState) -> dict:
    return compiled_policy_intelligence.invoke(
        {
            "policy_number": state["policy_number"],
            "customer_id": state["customer_id"],
            "vehicle_registration": state["vehicle_registration"],
        },
        config={"recursion_limit": 50},
    )


def run_customer(state: MainState) -> dict:
    return compiled_customer_history.invoke(
        {"customer_id": state["customer_id"]},
        config={"recursion_limit": 50},
    )


def run_document(state: MainState) -> dict:
    return compiled_document_intelligence.invoke(
        {
            "customer_id": state["customer_id"],
            "policy_number": state["policy_number"],
            "vehicle_registration": state["vehicle_registration"],
            "documents_submitted": state.get("documents_submitted", []),
            "uploaded_document_paths": state.get("uploaded_document_paths", []),
            "uploaded_document_types": state.get("uploaded_document_types", []),
        },
        config={"recursion_limit": 50},
    )


def run_police(state: MainState) -> dict:
    result = compiled_police_report_verification.invoke(
        {
            "police_report_number": state.get("police_report_number", ""),
            "vehicle_registration": state["vehicle_registration"],
            "incident_date": state.get("incident_date", ""),
            "customer_id": state["customer_id"],
        },
        config={"recursion_limit": 50},
    )
    combined_findings = result.get("findings_list", [])
    text_finding = result.get("findings", "")
    if text_finding:
        combined_findings.append(text_finding)
    return {
        **{k: v for k, v in result.items() if k not in ("findings", "findings_list")},
        "findings": combined_findings,
        "police_report_findings_text": text_finding,
    }


def run_damage(state: MainState) -> dict:
    return compiled_damage_assessment.invoke(
        {
            "vehicle_registration": state["vehicle_registration"],
            "market_value": state.get("market_value", 0.0),
            "damage_description": state.get("damage_description", ""),
            "uploaded_document_paths": state.get("uploaded_document_paths", []),
            "uploaded_document_types": state.get("uploaded_document_types", []),
        },
        config={"recursion_limit": 50},
    )


def run_fraud(state: MainState) -> dict:
    return compiled_fraud_investigation.invoke(
        {
            "customer_id": state["customer_id"],
            "vehicle_registration": state["vehicle_registration"],
            "policy_number": state["policy_number"],
            "claim_amount": state.get("claim_amount", 0.0),
            "market_value": state.get("market_value", 0.0),
        },
        config={"recursion_limit": 50},
    )


# ---------------------------------------------------------------------------
# Aggregator / recommendation / communication nodes
# ---------------------------------------------------------------------------


def run_risk_assessment(state: MainState) -> dict:
    return compiled_risk_assessment.invoke(state, config={"recursion_limit": 50})


def run_recommendation(state: MainState) -> dict:
    return compiled_recommendation.invoke(state, config={"recursion_limit": 50})


def run_communication(state: MainState) -> dict:
    comm_input = {
        "customer_id": state.get("customer_id", ""),
        "claim_id": state.get("claim_id", ""),
        "customer_name": state.get("customer_name", ""),
        "customer_phone": state.get("customer_phone", ""),
        "customer_email": state.get("customer_email", ""),
        "final_recommendation": state.get("final_recommendation", ""),
        "recommendation_category": state.get("recommendation_category", ""),
        "rationale": state.get("rationale", ""),
        "settlement_amount": state.get("settlement_amount", 0.0),
        "conditions": state.get("conditions", []),
        "actions": state.get("actions", []),
        "vehicle_registration": state.get("vehicle_registration", ""),
    }
    return compiled_customer_communication.invoke(comm_input, config={"recursion_limit": 50})


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

builder = StateGraph(MainState)

builder.add_node("run_vehicle", run_vehicle)
builder.add_node("run_policy", run_policy)
builder.add_node("run_customer", run_customer)
builder.add_node("run_document", run_document)
builder.add_node("run_police", run_police)
builder.add_node("run_damage", run_damage)
builder.add_node("run_fraud", run_fraud)
builder.add_node("run_risk_assessment", run_risk_assessment)
builder.add_node("run_recommendation", run_recommendation)
builder.add_node("run_communication", run_communication)

# Launch independent checks, then run the checks that use vehicle valuation.
builder.add_edge(START, "run_vehicle")
builder.add_edge(START, "run_policy")
builder.add_edge(START, "run_customer")
builder.add_edge(START, "run_document")
builder.add_edge(START, "run_police")
builder.add_edge("run_vehicle", "run_damage")
builder.add_edge("run_vehicle", "run_fraud")

# Wait for results from both stages before scoring.
builder.add_edge(
    ["run_vehicle", "run_policy", "run_customer", "run_document",
     "run_police", "run_damage", "run_fraud"],
    "run_risk_assessment",
)

# Sequential tail
builder.add_edge("run_risk_assessment", "run_recommendation")
builder.add_edge("run_recommendation", "run_communication")
builder.add_edge("run_communication", END)

compiled_main = builder.compile()
compiled_main.default_recursion_limit = 100
