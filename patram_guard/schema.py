"""Core data schemas for PatramGuard (Track 3 — Zero Silent Errors)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TriageStatus = Literal["accept", "send_for_review", "abstain"]

GRADE_POINT_MAP: dict[str, float] = {
    "O": 10.0,
    "A+": 9.0,
    "A": 8.0,
    "B+": 7.0,
    "B": 6.0,
    "C": 5.0,
    "P": 4.0,
    "D": 4.0,
    "F": 0.0,
    "AB": 0.0,
}


@dataclass
class SubjectRow:
    code: str
    name: str
    credits: float
    grade: str | None = None
    grade_points: float | None = None
    marks_obtained: float | None = None
    max_marks: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MarksheetExtraction:
    """Structured extraction returned by Patram 1.5."""

    student_name: str | None = None
    roll_number: str | None = None
    semester: str | None = None
    institution: str | None = None
    subjects: list[SubjectRow] = field(default_factory=list)
    reported_total_credits: float | None = None
    reported_sgpa: float | None = None
    reported_result: str | None = None  # PASS / FAIL / ATKT / ABSTAIN
    raw_text: str = ""
    model_abstained: bool = False
    parse_error: str | None = None
    suspicious_instruction_detected: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["subjects"] = [s.to_dict() for s in self.subjects]
        return data


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: Literal["critical", "warning", "info"]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TriageDecision:
    """Final Track 3 output: accept | send_for_review | abstain."""

    doc_id: str
    status: TriageStatus
    confidence: float  # calibrated score in [0.0, 1.0]
    predicted_sgpa: float | None
    predicted_result: str | None
    reasons: list[str]
    checks: list[CheckResult]
    agreement_score: float | None = None
    crop_agreement_score: float | None = None
    extraction: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "status": self.status,
            "confidence": round(self.confidence, 4),
            "predicted_sgpa": self.predicted_sgpa,
            "predicted_result": self.predicted_result,
            "reasons": self.reasons,
            "checks": [c.to_dict() for c in self.checks],
            "agreement_score": (
                None if self.agreement_score is None else round(self.agreement_score, 4)
            ),
            "crop_agreement_score": (
                None
                if self.crop_agreement_score is None
                else round(self.crop_agreement_score, 4)
            ),
            "extraction": self.extraction,
        }
