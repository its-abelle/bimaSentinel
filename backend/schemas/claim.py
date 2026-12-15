from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_serializer, field_validator


class ClaimCreate(BaseModel):
    vehicle_registration: str
    customer_id: str
    policy_number: str
    documents_submitted: list[str] = Field(default_factory=list)
    police_report_number: str = ""
    incident_date: str = ""
    damage_description: str = ""
    claim_amount: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    customer_name: str = ""
    customer_email: str = ""
    customer_phone: str = ""


class ClaimResponse(BaseModel):
    id: str
    status: str
    vehicle_registration: str
    customer_id: str
    policy_number: str
    incident_date: str
    police_report_number: str
    damage_description: str
    claim_amount: float
    customer_name: str
    customer_email: str
    customer_phone: str

    overall_risk_score: int
    overall_risk_level: str
    final_recommendation: str
    recommendation_category: str
    rationale: str
    conditions: list[str]
    actions: list[str]
    settlement_amount: float
    breakdown: dict[str, Any]
    findings: list[str]
    evidence: list[dict[str, Any]]

    human_decision: str | None
    human_decision_notes: str
    human_decision_at: datetime | None

    created_at: str
    updated_at: str

    model_config = {"from_attributes": True}

    @field_serializer("created_at", "updated_at")
    @classmethod
    def serialize_dt(cls, v: datetime | str | None) -> str:
        if isinstance(v, datetime):
            return v.isoformat()
        return v or ""

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def coerce_dt(cls, v: datetime | str | None) -> str:
        if isinstance(v, datetime):
            return v.isoformat()
        return v or ""


class ClaimListSummary(BaseModel):
    id: str
    status: str
    customer_name: str
    vehicle_registration: str
    overall_risk_level: str
    overall_risk_score: int
    final_recommendation: str
    recommendation_category: str
    settlement_amount: float
    human_decision: str | None
    created_at: str

    model_config = {"from_attributes": True}

    @field_serializer("created_at")
    @classmethod
    def serialize_dt(cls, v: datetime | str | None) -> str:
        if isinstance(v, datetime):
            return v.isoformat()
        return v or ""

    @field_validator("created_at", mode="before")
    @classmethod
    def coerce_dt(cls, v: datetime | str | None) -> str:
        if isinstance(v, datetime):
            return v.isoformat()
        return v or ""


class DecisionCreate(BaseModel):
    decision: str = Field(..., pattern=r"^(APPROVE|REJECT|CONDITIONAL)$")
    reviewer: str = Field(..., min_length=2, max_length=100)
    notes: str = ""

    @field_validator("reviewer", "notes", mode="before")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip() if isinstance(v, str) else v


class ClaimEventResponse(BaseModel):
    id: int
    claim_id: str
    event_type: str
    actor: str
    created_at: datetime
    payload: dict[str, Any]

    model_config = {"from_attributes": True}
