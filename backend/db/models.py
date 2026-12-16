import uuid
from datetime import UTC, datetime

from sqlalchemy import Boolean, Column, DateTime, Enum, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.sqlite import JSON
from sqlalchemy.orm import relationship

from backend.db.database import Base

CLAIM_STATUS = Enum(
    "pending",
    "investigating",
    "failed",
    "stopped",
    "completed",
    "decision_pending",
    "finalized",
    name="claim_status",
)


class Claim(Base):
    __tablename__ = "claims"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    status = Column(CLAIM_STATUS, default="pending", nullable=False)
    investigation_id = Column(String(36), nullable=True)

    # --- Input fields ---
    vehicle_registration = Column(String(20), nullable=False)
    customer_id = Column(String(50), nullable=False)
    policy_number = Column(String(50), nullable=False)
    documents_submitted = Column(JSON, default=list)
    police_report_number = Column(String(50), default="")
    incident_date = Column(String(20), default="")
    damage_description = Column(Text, default="")
    claim_amount = Column(Float, default=0.0)
    customer_name = Column(String(100), default="")
    customer_email = Column(String(100), default="")
    customer_phone = Column(String(20), default="")

    # --- Vehicle ---
    vehicle_verified = Column(Boolean, default=False)
    registration_valid = Column(Boolean, default=False)
    policy_vehicle_match = Column(Boolean, default=False)
    owner_matches = Column(Boolean, default=False)
    vehicle_age = Column(Integer, default=0)
    market_value = Column(Float, default=0.0)
    estimated_original_value = Column(Float, default=0.0)
    depreciation_percentage = Column(Float, default=0.0)
    previous_claims = Column(Integer, default=0)
    previous_accidents = Column(Integer, default=0)
    previous_owners = Column(Integer, default=0)
    writeoff_history = Column(String(50), default="")
    outstanding_financing = Column(String(50), default="")
    commercial_usage = Column(Boolean, default=False)
    high_risk_model = Column(Boolean, default=False)
    blacklisted = Column(Boolean, default=False)
    stolen = Column(Boolean, default=False)
    vehicle_risk_score = Column(Integer, default=0)
    vehicle_risk_level = Column(String(20), default="")
    make = Column(String(50), default="")
    model = Column(String(50), default="")
    manufacture_year = Column(Integer, default=0)

    # --- Policy ---
    policy_found = Column(Boolean, default=False)
    policy_type = Column(String(50), default="")
    policy_status = Column(String(50), default="")
    insurance_company = Column(String(100), default="")
    coverage_match = Column(Boolean, default=False)
    policy_active = Column(Boolean, default=False)
    premium_paid = Column(Boolean, default=False)
    premium_amount = Column(Float, default=0.0)
    excess_amount = Column(Float, default=0.0)
    active_exclusions = Column(JSON, default=list)
    coverage_limits = Column(JSON, default=dict)
    policy_start_date = Column(String(20), default="")
    policy_end_date = Column(String(20), default="")
    claim_filing_date = Column(String(20), default="")
    claim_near_start = Column(Boolean, default=False)
    coverage_gap = Column(Boolean, default=False)
    policy_risk_score = Column(Integer, default=0)
    policy_risk_level = Column(String(20), default="")

    # --- Customer ---
    customer_found = Column(Boolean, default=False)
    full_name = Column(String(100), default="")
    id_number = Column(String(50), default="")
    phone = Column(String(20), default="")
    email = Column(String(100), default="")
    occupation = Column(String(100), default="")
    customer_since = Column(String(20), default="")
    kyc_verified = Column(Boolean, default=False)
    license_valid = Column(Boolean, default=False)
    license_class = Column(String(20), default="")
    license_expiry_date = Column(String(20), default="")
    claim_count_total = Column(Integer, default=0)
    claim_frequency = Column(String(20), default="")
    has_fraud_flag = Column(Boolean, default=False)
    fraud_flag_reason = Column(String(200), default="")
    payment_defaults = Column(Integer, default=0)
    payment_history = Column(String(50), default="")
    total_premium_paid = Column(Float, default=0.0)
    customer_risk_score = Column(Integer, default=0)
    customer_risk_level = Column(String(20), default="")

    # --- Document ---
    docs_submitted = Column(Integer, default=0)
    id_valid = Column(Boolean, default=False)
    police_abstract_valid = Column(Boolean, default=False)
    p50_form_valid = Column(Boolean, default=False)
    kra_pin_valid = Column(Boolean, default=False)
    driving_license_valid = Column(Boolean, default=False)
    claimant_name_consistent = Column(Boolean, default=False)
    all_docs_age_valid = Column(Boolean, default=False)
    expired_docs = Column(JSON, default=list)
    missing_docs = Column(JSON, default=list)
    field_inconsistencies = Column(JSON, default=list)
    document_id_number = Column(String(50), default="")
    document_risk_score = Column(Integer, default=0)
    document_risk_level = Column(String(20), default="")

    # --- Police ---
    report_found = Column(Boolean, default=False)
    report_valid = Column(Boolean, default=False)
    report_number = Column(String(50), default="")
    incident_type = Column(String(50), default="")
    report_date = Column(String(20), default="")
    days_between_incident_and_report = Column(Integer, default=0)
    date_gap_acceptable = Column(Boolean, default=False)
    reporting_station = Column(String(100), default="")
    station_valid = Column(Boolean, default=False)
    officer_name = Column(String(100), default="")
    officer_badge = Column(String(50), default="")
    officer_verified = Column(Boolean, default=False)
    report_matches_vehicle = Column(Boolean, default=False)
    report_matches_customer = Column(Boolean, default=False)
    police_risk_score = Column(Integer, default=0)
    police_risk_level = Column(String(20), default="")
    police_report_findings_text = Column(Text, default="")

    # --- Damage ---
    damage_assessed = Column(Boolean, default=False)
    severity = Column(String(20), default="")
    estimated_repair_cost = Column(Float, default=0.0)
    vehicle_market_value = Column(Float, default=0.0)
    repair_to_value_ratio = Column(Float, default=0.0)
    is_total_loss = Column(Boolean, default=False)
    repair_time_days = Column(Integer, default=0)
    parts_required = Column(JSON, default=list)
    garage_name = Column(String(100), default="")
    garage_accreditation = Column(String(50), default="")
    multiple_quotes = Column(Boolean, default=False)
    quote_variance_pct = Column(Float, default=0.0)
    has_prior_unrepaired_damage = Column(Boolean, default=False)
    damage_risk_score = Column(Integer, default=0)
    damage_risk_level = Column(String(20), default="")

    # --- Fraud ---
    entity_blacklisted = Column(Boolean, default=False)
    blacklist_reason = Column(String(200), default="")
    fraud_cases_found = Column(JSON, default=list)
    applicable_rules = Column(JSON, default=list)
    risk_rule_matches = Column(JSON, default=list)
    total_rule_weight = Column(Integer, default=0)
    fraud_risk_score = Column(Integer, default=0)
    fraud_risk_level = Column(String(20), default="")

    # --- Aggregator ---
    overall_risk_score = Column(Integer, default=0)
    overall_risk_level = Column(String(20), default="")
    override_reason = Column(Text, default="")
    breakdown = Column(JSON, default=dict)

    # --- Recommendation ---
    final_recommendation = Column(String(50), default="")
    recommendation_category = Column(String(50), default="")
    rationale = Column(Text, default="")
    settlement_amount = Column(Float, default=0.0)
    settlement_currency = Column(String(10), default="KES")
    conditions = Column(JSON, default=list)
    actions = Column(JSON, default=list)

    # --- Communication ---
    email_subject = Column(String(200), default="")
    email_body = Column(Text, default="")
    sms_body = Column(Text, default="")
    send_email = Column(Boolean, default=False)
    send_sms = Column(Boolean, default=False)
    channels = Column(JSON, default=list)

    # --- Accumulated ---
    findings = Column(JSON, default=list)
    evidence = Column(JSON, default=list)

    # --- Human decision (dashboard) ---
    human_decision = Column(String(20), nullable=True)
    human_decision_notes = Column(Text, default="")
    human_decision_at = Column(DateTime, nullable=True)
    human_decision_by = Column(String(100), nullable=True)

    # --- Timestamps ---
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # --- Relations ---
    documents = relationship("Document", back_populates="claim", cascade="all, delete-orphan")
    events = relationship("ClaimEvent", back_populates="claim", cascade="all, delete-orphan")


class Document(Base):
    __tablename__ = "documents"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    claim_id = Column(String(36), ForeignKey("claims.id"), nullable=False)
    doc_type = Column(String(50), default="")
    filename = Column(String(255), nullable=False)
    stored_path = Column(String(500), nullable=False)
    uploaded_at = Column(DateTime, default=datetime.utcnow)

    claim = relationship("Claim", back_populates="documents")


class ClaimEvent(Base):
    """Append-only audit trail of investigation results and officer decisions."""

    __tablename__ = "claim_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    claim_id = Column(String(36), ForeignKey("claims.id"), nullable=False, index=True)
    event_type = Column(String(50), nullable=False)
    actor = Column(String(100), nullable=False, default="system")
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(UTC).replace(tzinfo=None))
    payload = Column(JSON, default=dict)

    claim = relationship("Claim", back_populates="events")


class Officer(Base):
    """A claims officer who can sign in, review claims and record decisions."""

    __tablename__ = "officers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(100), nullable=False, unique=True)
    display_name = Column(String(100), nullable=False)
    role = Column(Enum("officer", "admin", name="officer_role"), nullable=False, default="officer")
    password_hash = Column(String(300), nullable=False)
    # Set at startup for an officer the environment no longer configures; such officers cannot sign in.
    disabled = Column(Boolean, nullable=False, default=False, server_default="0")
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(UTC).replace(tzinfo=None))


class OfficerSession(Base):
    """A signed-in browser session. Only the SHA-256 of the cookie token is stored."""

    __tablename__ = "officer_sessions"

    token_hash = Column(String(64), primary_key=True)
    officer_id = Column(Integer, ForeignKey("officers.id"), nullable=False, index=True)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(UTC).replace(tzinfo=None))
    expires_at = Column(DateTime, nullable=False)

    officer = relationship("Officer", lazy="joined")
