def aggregate_risk(inputs: dict) -> dict:
    """Aggregate all sub-graph risk scores into final score."""
    scores = []
    levels = []
    findings = []
    evidence = []
    missing = []

    agent_fields = [
        ("vehicle", "vehicle_risk_score", "vehicle_risk_level"),
        ("policy", "policy_risk_score", "policy_risk_level"),
        ("customer", "customer_risk_score", "customer_risk_level"),
        ("document", "document_risk_score", "document_risk_level"),
        ("police", "police_risk_score", "police_risk_level"),
        ("damage", "damage_risk_score", "damage_risk_level"),
        ("fraud", "fraud_risk_score", "fraud_risk_level"),
    ]

    # Domains with evidence gaps, even where a known elevated severity was kept.
    incomplete = set(inputs.get("incomplete_domains") or ())

    for name, score_key, level_key in agent_fields:
        score = inputs.get(score_key)
        level = inputs.get(level_key, "UNKNOWN")
        if (
            not isinstance(score, (int, float))
            or not 0 <= score <= 100
            or level not in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
        ):
            missing.append(name)
            score, level = 0, "UNKNOWN"
        scores.append(score)
        levels.append(level)
        if level == "CRITICAL":
            findings.append(f"{name.title()}: CRITICAL — overriding")
            evidence.append({"key": f"{name.title()} Risk", "value": "CRITICAL"})

    gap_domains = [name for name, _, _ in agent_fields if name in missing or name in incomplete]
    if "CRITICAL" in levels:
        # A known CRITICAL result stands even while other evidence is incomplete.
        overall = 100
        level = "CRITICAL"
        rec = "FAIL"
        override = "One or more sub-agents returned CRITICAL risk"
        if gap_domains:
            override += f"; checks with evidence gaps: {', '.join(gap_domains)}"
    elif gap_domains:
        overall, level, rec = 0, "UNKNOWN", "WARNING"
        override = f"Checks without a usable or complete risk result: {', '.join(gap_domains)}"
        findings.append(override)
    else:
        weights = {"vehicle": 20, "policy": 15, "customer": 15, "document": 10, "police": 10, "damage": 15, "fraud": 15}
        total_weight = sum(weights.values())
        weighted = sum(scores[i] * list(weights.values())[i] for i in range(len(scores))) / total_weight
        overall = round(weighted)

        if overall >= 61:
            level = "CRITICAL"; rec = "FAIL"; override = ""
        elif overall >= 41:
            level = "HIGH"; rec = "WARNING"; override = ""
        elif overall >= 21:
            level = "MEDIUM"; rec = "PASS"; override = ""
        else:
            level = "LOW"; rec = "PASS"; override = ""

        high_count = sum(1 for l in levels if l == "HIGH")
        if high_count >= 3:
            overall = max(overall, 80)
            level = "CRITICAL"
            rec = "FAIL"
            override = f"{high_count} sub-agents returned HIGH risk — escalated to CRITICAL"

    confidence = min(overall / 100.0 + 0.3, 1.0) if level in ("CRITICAL", "HIGH") else max(0.5, 1.0 - overall / 100.0)
    confidence = 0.0 if gap_domains else round(confidence, 2)

    breakdown = {}
    for index, (name, _, _) in enumerate(agent_fields):
        breakdown[name] = {"score": scores[index], "level": levels[index], "complete": name not in gap_domains}

    if level != "UNKNOWN":
        evidence.append({"key": "Overall Risk Score", "value": str(overall)})
    evidence.append({"key": "Overall Risk Level", "value": level})
    findings.append("Overall risk could not be assessed" if level == "UNKNOWN" else f"Overall risk assessment: {level} ({overall}/100)")

    return {
        "overall_risk_score": overall,
        "overall_risk_level": level,
        "recommendation": rec,
        "override_reason": override,
        "confidence": confidence,
        "breakdown": breakdown,
        "findings": findings,
        "evidence": [{**item, "domain": "assessment", "source": "aggregate_risk", "ref": None, "status": "checked"}
                     for item in evidence],
        "summary": f"{findings[-1]}. Recommendation: {rec}. {override}",
    }
