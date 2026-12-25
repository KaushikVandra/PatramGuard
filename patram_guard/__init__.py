"""PatramGuard: Triage-First Marksheet Verifier (Track 3 — Zero Silent Errors)."""

from .schema import CheckResult, GRADE_POINT_MAP, MarksheetExtraction, SubjectRow, TriageDecision, TriageStatus
from .verifier import verify_and_triage

__all__ = [
    "CheckResult",
    "GRADE_POINT_MAP",
    "MarksheetExtraction",
    "SubjectRow",
    "TriageDecision",
    "TriageStatus",
    "verify_and_triage",
]
