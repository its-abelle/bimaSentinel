from typing import TypedDict

class DocumentInputState(TypedDict):
    customer_id: str
    policy_number: str
    vehicle_registration: str
    documents_submitted: list

class DocumentOutputState(TypedDict):
    docs_submitted: int
    id_valid: bool
    police_abstract_valid: bool
    p50_form_valid: bool
    kra_pin_valid: bool
    driving_license_valid: bool
    document_id_number: str
    claimant_name_consistent: bool
    all_docs_age_valid: bool
    expired_docs: list[str]
    missing_docs: list[str]
    field_inconsistencies: list[str]
    document_risk_score: int
    document_risk_level: str
    recommendation: str
    findings: list[str]
    evidence: list[dict]
    confidence: float
    summary: str
