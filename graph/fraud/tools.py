import json
from langchain_core.tools import tool

from graph.fraud.repositories import (
    FraudCaseRepository,
    FraudRuleRepository,
    EntityBlacklistRepository,
)

_fraud_case_repo = FraudCaseRepository()
_fraud_rule_repo = FraudRuleRepository()
_blacklist_repo = EntityBlacklistRepository()


@tool
def check_entity_blacklist(entity_type: str, entity_id: str) -> str:
    """Check whether a customer, vehicle, or garage is on the fraud blacklist. Returns blacklist status and reason if found."""
    entry = _blacklist_repo.is_blacklisted(entity_id, entity_type)
    if not entry:
        return json.dumps({
            "blacklisted": False,
            "entity_type": entity_type,
            "entity_id": entity_id,
        })
    return json.dumps({
        "blacklisted": True,
        "entity_type": entry["entity_type"],
        "entity_id": entry["entity_id"],
        "reason": entry["reason"],
        "listed_date": entry["listed_date"],
    })


@tool
def evaluate_fraud_rules(customer_id: str, vehicle_reg: str, policy_number: str) -> str:
    """Evaluate the rules supported by available claim history and report the remaining rules."""
    all_rules = _fraud_rule_repo.get_all_rules()
    customer_cases = _fraud_case_repo.get_by_entity(customer_id, "Customer")

    # This source supports confirmed customer history. The remaining rules need
    # incident timestamps, a claim-linked garage, or additional records.
    evaluated = {"FR-008"}
    matching = [
        rule for rule in all_rules
        if rule["rule_id"] in evaluated and any(case.get("status") == "Confirmed" for case in customer_cases)
    ]
    return json.dumps({
        "customer_id": customer_id,
        "vehicle_reg": vehicle_reg,
        "policy_number": policy_number,
        "matching_rules_count": len(matching),
        "total_rule_weight": sum(rule["weight"] for rule in matching),
        "matching_rules": matching,
        "not_evaluated_rule_ids": [
            rule["rule_id"] for rule in all_rules if rule["rule_id"] not in evaluated
        ],
    })


@tool
def cross_reference_claim(customer_id: str, claim_amount: float, market_value: float) -> str:
    """Cross-reference claim amount against vehicle market value to detect anomalies. Returns whether claim exceeds threshold."""
    anomaly = False
    anomaly_reason = ""
    ratio = 0.0

    if market_value > 0:
        ratio = (claim_amount / market_value) * 100
        if ratio > 150:
            anomaly = True
            anomaly_reason = f"Claim amount ({claim_amount:,.0f}) exceeds market value ({market_value:,.0f}) by {ratio:.0f}% (threshold: 150%)"
        elif ratio > 100:
            anomaly_reason = f"Claim amount ({claim_amount:,.0f}) is close to market value ({market_value:,.0f}) — {ratio:.0f}%"
        else:
            anomaly_reason = f"Claim amount ({claim_amount:,.0f}) is within normal range ({ratio:.0f}% of market value)"

    return json.dumps({
        "claim_amount": claim_amount,
        "market_value": market_value,
        "ratio_pct": round(ratio, 1),
        "anomaly_detected": anomaly,
        "anomaly_reason": anomaly_reason,
    })


@tool
def check_fraud_patterns(vehicle_reg: str) -> str:
    """Check a vehicle for known fraud patterns such as staged accidents, history of suspicious claims, or previous investigations."""
    vehicle_cases = _fraud_case_repo.get_by_entity(vehicle_reg, "Vehicle")
    return json.dumps({
        "registration_number": vehicle_reg,
        "suspicious_activity": len(vehicle_cases) > 0,
        "fraud_cases": vehicle_cases,
        "patterns_found": [c["reason"] for c in vehicle_cases] if vehicle_cases else [],
    })


@tool
def calculate_fraud_risk(
    entity_blacklisted: bool = False,
    matching_rules_count: int = 0,
    total_rule_weight: int = 0,
    claim_amount_anomaly: bool = False,
    prior_fraud_cases: int = 0,
) -> str:
    """Calculate the fraud risk score, risk level, and recommendation based on all fraud investigation findings. Call this after gathering all data.

    Parameters:
        entity_blacklisted: whether any entity is on the fraud blacklist
        matching_rules_count: number of fraud rules that matched
        total_rule_weight: total weight of all matching rules
        claim_amount_anomaly: whether claim amount exceeds market value by >50%
        prior_fraud_cases: number of prior confirmed fraud cases
    """
    from graph.fraud.risk import compute_risk_score

    data = {
        "entity_blacklisted": entity_blacklisted,
        "matching_rules_count": matching_rules_count,
        "total_rule_weight": total_rule_weight,
        "claim_amount_anomaly": claim_amount_anomaly,
        "prior_fraud_cases": prior_fraud_cases,
    }
    result = compute_risk_score(data)
    return json.dumps({
        "risk_score": result["risk_score"],
        "risk_level": result["risk_level"],
        "recommendation": result["recommendation"],
        "findings": result["findings"],
    })
