import json
from datetime import datetime
from langchain_core.tools import tool

from graph.police.repositories import PoliceReportRepository, ValidStationRepository

_report_repo = PoliceReportRepository()
_station_repo = ValidStationRepository()


@tool
def verify_police_report(report_number: str) -> str:
    """Look up a police report by its report number. Returns the full report details if found."""
    report = _report_repo.get_by_report_number(report_number)
    if not report:
        return json.dumps({"found": False, "report_number": report_number})
    return json.dumps({"found": True, **report})


@tool
def check_report_date_consistency(report_number: str, incident_date: str) -> str:
    """Check whether the report was filed zero to fourteen days after the incident date."""
    report = _report_repo.get_by_report_number(report_number)
    if not report:
        return json.dumps({"found": False, "report_number": report_number})

    try:
        inc_date = datetime.strptime(incident_date, "%Y-%m-%d")
        rep_date = datetime.strptime(report["report_date"], "%Y-%m-%d")
    except (ValueError, KeyError):
        return json.dumps({"found": True, "report_number": report_number, "error": "Invalid date format"})

    days = (rep_date - inc_date).days
    return json.dumps({
        "found": True,
        "report_number": report_number,
        "incident_date": incident_date,
        "report_date": report["report_date"],
        "days_between": days,
        "acceptable": 0 <= days <= 14,
    })


@tool
def validate_reporting_station(report_number: str) -> str:
    """Check whether the police report's reporting station is a recognised/valid station."""
    report = _report_repo.get_by_report_number(report_number)
    if not report:
        return json.dumps({"found": False, "report_number": report_number})

    station_code = report.get("station_code", "")
    valid = _station_repo.is_valid_station(station_code)

    return json.dumps({
        "found": True,
        "report_number": report_number,
        "station_code": station_code,
        "station_name": report.get("reporting_station", ""),
        "valid": valid,
    })


@tool
def verify_officer_details(report_number: str) -> str:
    """Validate the officer badge number on a police report against known NPS records."""
    report = _report_repo.get_by_report_number(report_number)
    if not report:
        return json.dumps({"found": False, "report_number": report_number})

    badge = report.get("officer_badge", "")
    verified = _report_repo.validate_officer(badge)

    return json.dumps({
        "found": True,
        "report_number": report_number,
        "officer_name": report.get("officer_name", ""),
        "officer_badge": badge,
        "verified": verified,
    })


@tool
def check_report_vehicle_match(report_number: str, vehicle_registration: str) -> str:
    """Verify whether a police report references a specific vehicle registration number. Returns match status."""
    report = _report_repo.get_by_report_number(report_number)
    if not report:
        return json.dumps({"found": False, "report_number": report_number})

    matches = report.get("registration_number", "").upper() == vehicle_registration.upper()

    return json.dumps({
        "found": True,
        "report_number": report_number,
        "report_registration": report.get("registration_number", ""),
        "provided_registration": vehicle_registration,
        "matches": matches,
    })


@tool
def check_report_customer_match(report_number: str, customer_id: str) -> str:
    """Verify whether a police report was filed by a specific customer. Used to confirm the claimant and reporter match."""
    report = _report_repo.get_by_report_number(report_number)
    if not report:
        return json.dumps({"found": False, "report_number": report_number})

    matches = report.get("reported_by", "").upper() == customer_id.upper()

    return json.dumps({
        "found": True,
        "report_number": report_number,
        "reported_by": report.get("reported_by", ""),
        "provided_customer_id": customer_id,
        "matches": matches,
    })


@tool
def calculate_police_risk(
    report_found: bool = False,
    report_valid: bool = False,
    date_gap_acceptable: bool = True,
    station_valid: bool = True,
    officer_verified: bool = True,
    report_matches_vehicle: bool = True,
    report_matches_customer: bool = True,
    days_between_incident_and_report: int = 0,
    report_number: str = "",
    incident_type: str = "",
    incident_date: str = "",
    report_date: str = "",
    reporting_station: str = "",
    officer_name: str = "",
    officer_badge: str = "",
    findings: str = "",
) -> str:
    """Calculate the police report risk score, risk level, and recommendation based on all verification findings. Call this after gathering all data."""
    from graph.police.risk import compute_police_risk

    data = {
        "report_found": report_found,
        "report_valid": report_valid,
        "days_between_incident_and_report": days_between_incident_and_report,
        "station_valid": station_valid,
        "officer_verified": officer_verified,
        "report_matches_vehicle": report_matches_vehicle,
        "report_matches_customer": report_matches_customer,
    }
    result = compute_police_risk(data)

    return json.dumps({
        "risk_score": result["risk_score"],
        "risk_level": result["risk_level"],
        "recommendation": result["recommendation"],
        "findings": result["findings"],
        "evidence": result["evidence"],
    })
