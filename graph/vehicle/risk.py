from datetime import datetime


def compute_confidence(findings: dict) -> float:
    """Deterministic confidence score based on available data points."""
    weights = {
        "vehicle_found": 15,
        "registration_valid": 10,
        "policy_match": 15,
        "owner_verified": 15,
        "vin_present": 10,
        "history_available": 10,
        "accident_history": 10,
        "claims_history": 10,
        "market_value_available": 5,
        "financing_verified": 10,
    }

    total = 0
    if findings.get("vehicle_found"):
        total += weights["vehicle_found"]
    if findings.get("registration_valid"):
        total += weights["registration_valid"]
    if findings.get("policy_match"):
        total += weights["policy_match"]
    if findings.get("owner_verified"):
        total += weights["owner_verified"]
    if findings.get("vin_present"):
        total += weights["vin_present"]
    if findings.get("history_available"):
        total += weights["history_available"]
    if findings.get("accident_history"):
        total += weights["accident_history"]
    if findings.get("claims_history"):
        total += weights["claims_history"]
    if findings.get("market_value_available"):
        total += weights["market_value_available"]
    if findings.get("financing_verified"):
        total += weights["financing_verified"]

    return min(total, 100) / 100.0


def compute_risk_score(data: dict) -> dict:
    """Deterministic risk scoring. Returns (score, level, recommendation)."""
    score = 0
    findings = []
    evidence = []

    # --- Immediate FAIL conditions ---
    if data.get("stolen"):
        return {
            "risk_score": 100,
            "risk_level": "CRITICAL",
            "recommendation": "FAIL",
            "findings": ["Stolen Vehicle — immediate flag"],
            "evidence": [{"key": "Stolen Vehicle", "value": "Reported stolen"}],
        }

    if data.get("blacklisted"):
        return {
            "risk_score": 100,
            "risk_level": "CRITICAL",
            "recommendation": "FAIL",
            "findings": ["Blacklisted Vehicle — immediate flag"],
            "evidence": [{"key": "Blacklist", "value": "VIN or registration blacklisted"}],
        }

    # --- Write-off history ---
    writeoff = data.get("writeoff_history", "NONE")
    if writeoff != "NONE":
        score += 40
        findings.append(f"Previous write-off: {writeoff}")
        evidence.append({"key": "Write-Off History", "value": writeoff})

    # --- Ownership transfers ---
    owners = data.get("previous_owners", 0)
    if owners >= 4:
        score += 25
        findings.append("Frequent ownership transfers detected")
        evidence.append({"key": "Previous Owners", "value": str(owners)})
    elif owners >= 3:
        score += 15
        findings.append("Multiple previous owners")
        evidence.append({"key": "Previous Owners", "value": str(owners)})

    # --- Commercial usage ---
    if data.get("commercial_usage"):
        score += 30
        findings.append("Vehicle used for commercial purposes")
        evidence.append({"key": "Commercial Usage", "value": "Yes"})

    # --- High-risk model ---
    if data.get("high_risk_model"):
        score += 15
        findings.append("Vehicle is a high-risk theft target model")
        evidence.append({"key": "High-Risk Model", "value": "Yes"})

    # --- Outstanding financing ---
    financing = data.get("outstanding_financing", "NONE")
    if financing != "NONE":
        score += 10
        findings.append(f"Outstanding {financing.lower()} exists")
        evidence.append({"key": "Outstanding Financing", "value": financing})

    # --- Previous claims ---
    claims = data.get("previous_claims", 0)
    if claims >= 3:
        score += 20
        findings.append("Multiple previous claims filed for this vehicle")
    elif claims >= 1:
        score += 10
        findings.append(f"Vehicle has {claims} previous claim(s)")

    if claims > 0:
        evidence.append({"key": "Previous Claims", "value": str(claims)})

    # --- Previous accidents ---
    accidents = data.get("previous_accidents", 0)
    if accidents >= 2:
        score += 15
        findings.append("Multiple previous accidents recorded")
    elif accidents >= 1:
        score += 5
        findings.append("Vehicle has previous accident history")

    if accidents > 0:
        evidence.append({"key": "Previous Accidents", "value": str(accidents)})

    # --- Owner mismatch ---
    if not data.get("owner_matches", True):
        score += 40
        findings.append("Owner mismatch — claimant does not match registered owner")
        evidence.append({"key": "Owner Match", "value": "Mismatch"})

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
        "risk_score": score,
        "risk_level": level,
        "recommendation": recommendation,
        "findings": findings,
        "evidence": evidence,
    }


def build_findings_and_evidence(data: dict) -> tuple[list[str], list[dict]]:
    """Build the comprehensive findings and evidence arrays."""
    findings = []
    evidence = []

    # Registration
    if data.get("registration_valid"):
        findings.append("Registration number is valid")
    else:
        findings.append("Invalid registration number format")

    # Owner
    if data.get("owner_matches"):
        findings.append("Owner verified — matches claimant")
        evidence.append({"key": "Owner", "value": "Verified"})
    else:
        findings.append("Owner mismatch detected")
        evidence.append({"key": "Owner", "value": "Mismatch"})

    # Policy
    if data.get("policy_match"):
        findings.append("Vehicle covered by submitted policy")
        evidence.append({"key": "Policy Match", "value": "Yes"})
    else:
        findings.append("Vehicle NOT covered by submitted policy")
        evidence.append({"key": "Policy Match", "value": "No"})

    # VIN
    if data.get("vin_present"):
        evidence.append({"key": "VIN", "value": data.get("vin", "Present")})

    # Market value
    if data.get("market_value", 0) > 0:
        evidence.append({"key": "Market Value", "value": f"KSh {data['market_value']:,.0f}"})

    # Ownership transfers
    owners = data.get("previous_owners", 0)
    if owners > 0:
        evidence.append({"key": "Previous Owners", "value": str(owners)})
    if data.get("recent_transfer"):
        findings.append("Recent ownership transfer detected (within 90 days)")
        evidence.append({"key": "Recent Transfer", "value": "Yes"})
    if data.get("frequent_transfers"):
        findings.append("Frequent ownership transfers detected")
        evidence.append({"key": "Frequent Transfers", "value": "Yes"})

    # Vehicle age
    age = data.get("vehicle_age", 0)
    if age > 0:
        evidence.append({"key": "Vehicle Age", "value": f"{age} years"})

    # Depreciation
    dep = data.get("depreciation_percentage", 0)
    if dep > 0:
        evidence.append({"key": "Depreciation", "value": f"{dep:.1f}%"})

    return findings, evidence
