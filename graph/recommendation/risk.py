def generate_recommendation(inputs: dict) -> dict:
    risk_level = inputs.get("overall_risk_level", "UNKNOWN")
    risk_score = inputs.get("overall_risk_score", 0)
    confidence = inputs.get("confidence", 0)
    breakdown = inputs.get("breakdown", {})

    if risk_level not in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
        category = "MANUAL_REVIEW"
        rec = "MANUAL_REVIEW"
        settlement = 0
        conditions = ["Verify the missing investigation results before making a decision"]
        actions = ["Review the incomplete checks"]
        rationale = inputs.get("override_reason") or "One or more investigation checks did not produce a usable result."
    elif risk_level == "CRITICAL":
        category = "REJECT"
        rec = "REJECT_CLAIM"
        settlement = 0
        conditions = []
        actions = ["Flag for fraud investigation", "Notify underwriter", "Log in fraud database"]
        rationale = "Claim rejected due to critical risk assessment."
    elif risk_level == "HIGH":
        category = "MANUAL_REVIEW"
        rec = "MANUAL_REVIEW"
        settlement = 0
        conditions = ["Subject to adjuster physical inspection", "Require additional documentation"]
        actions = ["Assign to senior adjuster", "Schedule physical inspection", "Request police abstract verification"]
        rationale = "Claim requires manual review by senior adjuster due to high risk indicators."
    elif risk_level == "MEDIUM":
        category = "CONDITIONAL_APPROVE"
        rec = "CONDITIONAL_APPROVE"
        settlement = risk_score * 10000
        conditions = ["Subject to excess deduction", "Approved subject to documentation verification"]
        actions = ["Process with conditions", "Verify all documents before disbursement"]
        rationale = "Claim approved with conditions. Medium risk factors identified."
    else:
        category = "AUTO_APPROVE"
        rec = "AUTO_APPROVE"
        settlement = 500000
        conditions = ["Standard processing"]
        actions = ["Fast-track settlement", "Notify customer of approval"]
        rationale = "Low risk claim — eligible for automatic approval and fast-track settlement."

    findings = [f"Final recommendation: {rec}"]
    evidence = [{"key": "Recommendation Category", "value": category}]
    confidence_adj = max(confidence, 0.8) if risk_level in ("HIGH", "CRITICAL") else confidence

    return {
        "final_recommendation": rec,
        "recommendation_category": category,
        "rationale": rationale,
        "settlement_amount": settlement,
        "settlement_currency": "KES",
        "conditions": conditions,
        "actions": actions,
        "findings": findings,
        "evidence": evidence,
        "confidence": confidence_adj,
        "summary": f"Recommendation: {rec}. Category: {category}. Rationale: {rationale}",
    }
