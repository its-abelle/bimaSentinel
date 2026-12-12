from datetime import datetime


def compute_confidence(data: dict) -> float:
    """Deterministic confidence score based on available data points."""
    weights = {
        "id_checked": 15,
        "police_abstract_checked": 15,
        "p50_checked": 15,
        "kra_pin_checked": 15,
        "license_checked": 15,
        "name_consistency_checked": 10,
        "expiry_checked": 10,
        "missing_docs_checked": 5,
    }

    total = 0
    if data.get("id_valid") is not None:
        total += weights["id_checked"]
    if data.get("police_abstract_valid") is not None:
        total += weights["police_abstract_checked"]
    if data.get("p50_valid") is not None:
        total += weights["p50_checked"]
    if data.get("kra_pin_valid") is not None:
        total += weights["kra_pin_checked"]
    if data.get("license_valid") is not None:
        total += weights["license_checked"]
    if data.get("name_consistent") is not None:
        total += weights["name_consistency_checked"]
    if data.get("docs_age_valid") is not None:
        total += weights["expiry_checked"]
    if data.get("num_missing_docs") is not None:
        total += weights["missing_docs_checked"]

    return min(total, 100) / 100.0


def compute_risk_score(data: dict) -> dict:
    """Deterministic risk scoring for document intelligence. Returns score, level, recommendation, findings, and evidence."""
    score = 0
    findings = []
    evidence = []

    # --- Immediate FAIL conditions ---
    if not data.get("id_valid"):
        score += 100
        findings.append("ID Card missing or invalid format — immediate flag")
        evidence.append({"key": "ID Card", "value": "Invalid or missing"})

    if not data.get("police_abstract_valid"):
        score += 30
        findings.append("Police Abstract missing or invalid format")
        evidence.append({"key": "Police Abstract", "value": "Invalid or missing"})

    if not data.get("p50_valid"):
        score += 25
        findings.append("P50 Form missing or invalid format")
        evidence.append({"key": "P50 Form", "value": "Invalid or missing"})

    # --- Name inconsistency ---
    if not data.get("name_consistent", True):
        score += 40
        findings.append("Claimant name inconsistency detected across documents")
        evidence.append({"key": "Name Consistency", "value": "Mismatch"})

    # --- Missing documents ---
    missing = data.get("num_missing_docs", 0)
    if missing > 2:
        score += 20
        findings.append(f"Multiple missing required documents ({missing} missing)")
        evidence.append({"key": "Missing Documents", "value": str(missing)})
    elif missing > 0:
        score += 10
        findings.append(f"{missing} required document(s) missing")
        evidence.append({"key": "Missing Documents", "value": str(missing)})

    # --- Expired documents ---
    if not data.get("docs_age_valid", True):
        score += 15
        findings.append("One or more documents are expired")
        evidence.append({"key": "Document Age", "value": "Expired"})

    # --- KRA PIN ---
    if data.get("kra_pin_valid") is False:
        score += 10
        findings.append("KRA PIN Certificate missing or invalid")
        evidence.append({"key": "KRA PIN", "value": "Invalid or missing"})

    # --- Driving License ---
    if not data.get("license_valid"):
        score += 15
        findings.append("Driving License missing or invalid format")
        evidence.append({"key": "Driving License", "value": "Invalid or missing"})

    # --- Field inconsistencies ---
    field_issues = data.get("field_inconsistencies_count", 0)
    if field_issues > 0:
        score += min(field_issues * 5, 20)
        findings.append(f"{field_issues} field-level inconsistencies found")
        evidence.append({"key": "Field Inconsistencies", "value": str(field_issues)})

    # --- Determine level and recommendation ---
    if score >= 61:
        level = "CRITICAL"
        recommendation = "FAIL"
    elif score >= 41:
        level = "HIGH"
        recommendation = "WARNING"
    elif score >= 21:
        level = "MEDIUM"
        recommendation = "PASS"
    else:
        level = "LOW"
        recommendation = "PASS"

    return {
        "risk_score": min(score, 100),
        "risk_level": level,
        "recommendation": recommendation,
        "findings": findings,
        "evidence": evidence,
    }


def build_findings_and_evidence(data: dict) -> tuple[list[str], list[dict]]:
    """Build the comprehensive findings and evidence arrays."""
    findings = []
    evidence = []

    # Document validation results
    doc_labels = [
        ("id_valid", "ID Card", "ID Card"),
        ("police_abstract_valid", "Police Abstract", "Police Abstract"),
        ("p50_valid", "P50 Form", "P50 Form"),
        ("kra_pin_valid", "KRA PIN Certificate", "KRA PIN Certificate"),
        ("license_valid", "Driving License", "Driving License"),
    ]
    for key, label, evidence_key in doc_labels:
        val = data.get(key)
        if val is True:
            findings.append(f"{label} format valid")
            evidence.append({"key": evidence_key, "value": "Valid"})
        elif val is False:
            findings.append(f"{label} format invalid")
            evidence.append({"key": evidence_key, "value": "Invalid"})

    # Name consistency
    if data.get("name_consistent") is True:
        findings.append("Claimant name is consistent across all documents")
        evidence.append({"key": "Name Consistency", "value": "Consistent"})
    elif data.get("name_consistent") is False:
        findings.append("Claimant name inconsistency detected")
        evidence.append({"key": "Name Consistency", "value": "Mismatch"})

    # Document age
    if data.get("docs_age_valid") is True:
        findings.append("All documents are within their valid age limits")
        evidence.append({"key": "Document Age", "value": "All valid"})
    elif data.get("docs_age_valid") is False:
        findings.append("Some documents are expired or past their valid age")
        evidence.append({"key": "Document Age", "value": "Expired documents present"})

    # Missing docs
    missing = data.get("missing_docs", [])
    if missing:
        for md in missing:
            findings.append(f"Missing required document: {md}")
            evidence.append({"key": "Missing Document", "value": md})

    # ID number
    id_number = data.get("document_id_number", "")
    if id_number:
        evidence.append({"key": "ID Card Number", "value": id_number})

    return findings, evidence
