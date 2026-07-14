from typing import Optional
from pydantic import BaseModel, Field


class SourcedValue(BaseModel):
    value: str = ""
    page: Optional[int] = None
    section: Optional[str] = None


class Property(BaseModel):
    address: str = ""
    suite: str = ""
    square_footage: str = ""
    lease_type: str = ""  # NNN, gross, modified gross


class Parties(BaseModel):
    landlord: str = ""
    tenant_legal_name: str = ""
    tenant_dba: str = ""
    guarantor: str = ""


class Term(BaseModel):
    commencement_date: str = ""
    expiration_date: str = ""
    term_length_months: str = ""


class RentPeriod(BaseModel):
    period_start: str = ""
    period_end: str = ""
    rate_per_sqft: str = ""
    monthly_amount: str = ""
    annual_amount: str = ""


class Escalations(BaseModel):
    type: str = ""  # fixed_pct | cpi | step
    details: str = ""


class CAM(BaseModel):
    structure: str = ""  # fixed | pro_rata_actual | capped
    cap_details: str = ""


class RenewalOption(BaseModel):
    option_number: str = ""
    term_length: str = ""
    notice_deadline: str = ""
    rent_basis: str = ""


class TerminationRight(BaseModel):
    party: str = ""  # tenant | landlord
    conditions: str = ""
    fee: str = ""


class Insurance(BaseModel):
    required_coverage: list[str] = Field(default_factory=list)
    minimum_limits: str = ""
    additional_insured: str = ""


class DefaultTerms(BaseModel):
    events_of_default: str = ""
    cure_period_days: str = ""
    remedies: str = ""


class CriticalDate(BaseModel):
    date: str = ""
    event: str = ""
    notice_required_days: str = ""
    responsible_party: str = ""


class RiskFlag(BaseModel):
    flag: str = ""
    severity: str = "low"  # low | medium | high
    clause_reference: str = ""


class LeaseAbstraction(BaseModel):
    lease_id: str = ""
    source_filename: str = ""
    property: Property = Field(default_factory=Property)
    parties: Parties = Field(default_factory=Parties)
    term: Term = Field(default_factory=Term)
    rent_schedule: list[RentPeriod] = Field(default_factory=list)
    escalations: Escalations = Field(default_factory=Escalations)
    cam: CAM = Field(default_factory=CAM)
    renewal_options: list[RenewalOption] = Field(default_factory=list)
    termination_rights: list[TerminationRight] = Field(default_factory=list)
    insurance: Insurance = Field(default_factory=Insurance)
    default: DefaultTerms = Field(default_factory=DefaultTerms)
    critical_dates: list[CriticalDate] = Field(default_factory=list)
    risk_summary: list[RiskFlag] = Field(default_factory=list)

    @staticmethod
    def to_extraction_json_schema() -> dict:
        """Return a plain-JSON example structure to show the LLM as the target format."""
        return {
            "property": {"address": "", "suite": "", "square_footage": "", "lease_type": ""},
            "parties": {"landlord": "", "tenant_legal_name": "", "tenant_dba": "", "guarantor": ""},
            "term": {"commencement_date": "", "expiration_date": "", "term_length_months": ""},
            "rent_schedule": [{"period_start": "", "period_end": "", "rate_per_sqft": "",
                                "monthly_amount": "", "annual_amount": ""}],
            "escalations": {"type": "fixed_pct | cpi | step", "details": ""},
            "cam": {"structure": "fixed | pro_rata_actual | capped", "cap_details": ""},
            "renewal_options": [{"option_number": "", "term_length": "", "notice_deadline": "",
                                  "rent_basis": ""}],
            "termination_rights": [{"party": "tenant | landlord", "conditions": "", "fee": ""}],
            "insurance": {"required_coverage": [], "minimum_limits": "", "additional_insured": ""},
            "default": {"events_of_default": "", "cure_period_days": "", "remedies": ""},
            "critical_dates": [{"date": "", "event": "", "notice_required_days": "",
                                 "responsible_party": ""}],
            "risk_summary": [{"flag": "", "severity": "low | medium | high", "clause_reference": ""}],
        }
