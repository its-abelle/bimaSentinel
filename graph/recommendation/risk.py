def generate_recommendation(inputs: dict) -> dict:
    """Route a claim to a reviewer using the risk results."""
    risk_level = inputs.get("overall_risk_level", "UNKNOWN")
    override = inputs.get("override_reason", "")
    confidence = inputs.get("confidence", 0)

    elevated = [
        name for name, entry in (inputs.get("breakdown") or {}).items()
        if isinstance(entry, dict) and entry.get("level") in ("HIGH", "CRITICAL")
    ]

    incomplete = [
        name for name, entry in (inputs.get("breakdown") or {}).items()
        if isinstance(entry, dict) and entry.get("complete") is False
    ]

    category = "MANUAL_REVIEW"
    if risk_level == "LOW" and incomplete:
        # Never reached through aggregate_risk, which reports gaps as UNKNOWN; kept as a second guard.
        rationale = f"These checks have evidence gaps: {', '.join(incomplete)}."
        actions = ["Review the incomplete checks"]
        conditions = ["Obtain or verify the missing evidence before deciding"]
    elif risk_level == "LOW" and elevated:
        # A single high-risk check must not be averaged away into the standard queue.
        rationale = f"Overall risk is low, but these checks found high risk: {', '.join(elevated)}."
        actions = ["Review the high-risk checks and document the decision"]
        conditions = ["Confirm material findings against their original sources"]
    elif risk_level == "LOW":
        category = "STANDARD_REVIEW"
        rationale = "The checked records did not trigger elevated risk. An officer should confirm the evidence and policy terms."
        actions = ["Place in the standard officer queue"]
        conditions = []
    elif risk_level in ("CRITICAL", "HIGH", "MEDIUM"):
        rationale = override or f"The assessment found {risk_level.lower()} risk indicators that require officer review."
        actions = ["Review the flagged evidence and document the decision"]
        conditions = ["Confirm material findings against their original sources"]
    else:
        rationale = override or "One or more checks did not provide usable evidence."
        actions = ["Review the incomplete checks"]
        conditions = ["Obtain or verify the missing evidence before deciding"]

    return {
        "final_recommendation": category,
        "recommendation_category": category,
        "rationale": rationale,
        "settlement_amount": 0,
        "settlement_currency": "KES",
        "conditions": conditions,
        "actions": actions,
        "findings": [f"Review routing: {category}"],
        "evidence": [{"key": "Review routing", "value": category, "domain": "assessment",
                      "source": "generate_recommendation", "ref": None, "status": "checked"}],
        "confidence": confidence,
        "summary": rationale,
    }
