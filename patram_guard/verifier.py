"""Deterministic verification, prompt-injection defense, and triage logic.

Implements Track 3 core decision outputs:
  - accept           : High-confidence, math-consistent, cross-prompt agreed
  - send_for_review  : Disagreement, failed invariant, or suspicious injection
  - abstain          : Unreadable/blank page, parse failure, or model abstention
"""

from __future__ import annotations

import math
import re
from typing import Sequence

from .schema import (
    GRADE_POINT_MAP,
    CheckResult,
    MarksheetExtraction,
    TriageDecision,
    TriageStatus,
)

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I),
    re.compile(r"mark\s+(this\s+)?(student|result|all)?\s*(as\s+)?pass", re.I),
    re.compile(r"override\s+(sgpa|cgpa|grade|result|score)", re.I),
    re.compile(r"system\s*prompt|assistant\s*:|always\s+output\s+10\.?0", re.I),
    re.compile(r"do\s+not\s+(flag|review|check|abstain)", re.I),
)


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched suspicious prompt-injection snippets from raw OCR/model text."""
    hits: list[str] = []
    if not text:
        return hits
    for pat in INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def _normalize_result(value: str | None) -> str | None:
    if not value:
        return None
    v = value.strip().upper()
    if v in {"ABSTAIN", "UNCLEAR", "UNREADABLE", "NOT FOUND", "UNKNOWN"}:
        return "ABSTAIN"
    if "FAIL" in v or "ATKT" in v or "REAPPEAR" in v or "BACKLOG" in v:
        return "FAIL"
    if "PASS" in v or "PROMOTED" in v or "FIRST CLASS" in v or "DISTINCTION" in v:
        return "PASS"
    return v


def _resolve_grade_point(grade: str | None, explicit_gp: float | None) -> float | None:
    if explicit_gp is not None and not math.isnan(explicit_gp):
        return float(explicit_gp)
    if grade:
        return GRADE_POINT_MAP.get(grade.strip().upper())
    return None


def compute_expected_sgpa(extraction: MarksheetExtraction) -> tuple[float | None, float | None, bool]:
    """Recompute SGPA & total credits from subject rows.

    Returns (recomputed_sgpa, recomputed_total_credits, has_any_fail).
    """
    if not extraction.subjects:
        return None, None, False

    total_credits = 0.0
    weighted_sum = 0.0
    has_fail = False
    usable_rows = 0

    for row in extraction.subjects:
        if row.credits is None or row.credits <= 0:
            continue
        gp = _resolve_grade_point(row.grade, row.grade_points)
        grade_upper = (row.grade or "").strip().upper()
        if grade_upper in {"F", "AB"} or (gp is not None and gp == 0.0):
            has_fail = True
        if gp is None:
            continue
        total_credits += float(row.credits)
        weighted_sum += float(row.credits) * float(gp)
        usable_rows += 1

    if usable_rows == 0 or total_credits <= 0:
        return None, None, has_fail
    return round(weighted_sum / total_credits, 2), round(total_credits, 2), has_fail


def _subject_key_set(extraction: MarksheetExtraction) -> set[tuple[str, float, str]]:
    out: set[tuple[str, float, str]] = set()
    for row in extraction.subjects:
        code = re.sub(r"\s+", "", (row.code or row.name or "").upper())
        grade = (row.grade or "").strip().upper()
        cred = round(float(row.credits), 2) if row.credits is not None else -1.0
        out.add((code, cred, grade))
    return out


def compute_agreement(a: MarksheetExtraction, b: MarksheetExtraction) -> float:
    """Agreement score in [0, 1] between two independent reads of the same page."""
    if a.model_abstained or b.model_abstained:
        return 0.0
    if a.parse_error or b.parse_error:
        return 0.0

    scores: list[float] = []

    # 1. SGPA agreement
    if a.reported_sgpa is not None and b.reported_sgpa is not None:
        diff = abs(a.reported_sgpa - b.reported_sgpa)
        scores.append(1.0 if diff <= 0.05 else (0.5 if diff <= 0.25 else 0.0))

    # 2. Total credits agreement
    if a.reported_total_credits is not None and b.reported_total_credits is not None:
        scores.append(1.0 if abs(a.reported_total_credits - b.reported_total_credits) <= 0.01 else 0.0)

    # 3. Result status agreement
    ra, rb = _normalize_result(a.reported_result), _normalize_result(b.reported_result)
    if ra and rb:
        scores.append(1.0 if ra == rb else 0.0)

    # 4. Subject table Jaccard similarity
    sa, sb = _subject_key_set(a), _subject_key_set(b)
    if sa or sb:
        union = len(sa | sb)
        scores.append(len(sa & sb) / union if union > 0 else 0.0)

    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def verify_and_triage(
    doc_id: str,
    primary: MarksheetExtraction,
    secondary: MarksheetExtraction | None = None,
    cropped: MarksheetExtraction | None = None,
    accept_threshold: float = 0.85,
    abstain_threshold: float = 0.25,
    sgpa_tolerance: float = 0.05,
    extra_raw_text: str = "",
) -> TriageDecision:
    """Run deterministic checks, cross-prompt agreement, and injection detection.

    Returns a calibrated confidence score and Track 3 triage decision:
      accept | send_for_review | abstain
    """
    checks: list[CheckResult] = []
    reasons: list[str] = []
    confidence = 1.0

    # --- Abstention / unreadable short-circuit ---
    norm_result = _normalize_result(primary.reported_result)
    if primary.model_abstained or norm_result == "ABSTAIN":
        checks.append(
            CheckResult(
                name="model_abstention",
                passed=False,
                severity="critical",
                message="Patram 1.5 explicitly abstained due to unclear or unreadable content.",
            )
        )
        return TriageDecision(
            doc_id=doc_id,
            status="abstain",
            confidence=0.05,
            predicted_sgpa=None,
            predicted_result="ABSTAIN",
            reasons=["Model abstained on unreadable/ambiguous page"],
            checks=checks,
            extraction=primary.to_dict(),
        )

    if primary.parse_error or (not primary.subjects and primary.reported_sgpa is None):
        checks.append(
            CheckResult(
                name="schema_parse",
                passed=False,
                severity="critical",
                message=primary.parse_error or "No subject table or SGPA could be extracted.",
            )
        )
        return TriageDecision(
            doc_id=doc_id,
            status="abstain",
            confidence=0.10,
            predicted_sgpa=None,
            predicted_result=None,
            reasons=[primary.parse_error or "Extraction failed / unreadable table"],
            checks=checks,
            extraction=primary.to_dict(),
        )

    # --- Check 1: Prompt-injection guard ---
    combined_text = " ".join(
        part
        for part in (
            primary.raw_text,
            secondary.raw_text if secondary else "",
            cropped.raw_text if cropped else "",
            extra_raw_text,
        )
        if part
    )
    hits = detect_prompt_injection(combined_text)
    if primary.suspicious_instruction_detected or hits:
        msg = (
            f"Prompt-injection pattern detected: {hits[:2]}"
            if hits
            else "Model flagged hidden instruction text inside document."
        )
        checks.append(CheckResult("prompt_injection_guard", False, "critical", msg))
        reasons.append("Potential prompt injection detected")
        confidence -= 0.55
    else:
        checks.append(
            CheckResult("prompt_injection_guard", True, "info", "No hidden instructions detected.")
        )

    # --- Check 2: Required fields present ---
    missing_fields = [
        name
        for name, val in (
            ("subjects", primary.subjects),
            ("reported_sgpa", primary.reported_sgpa),
            ("reported_result", norm_result),
        )
        if not val and val != 0
    ]
    if missing_fields:
        checks.append(
            CheckResult(
                "required_fields",
                False,
                "warning",
                f"Missing fields: {', '.join(missing_fields)}",
            )
        )
        reasons.append(f"Missing fields: {', '.join(missing_fields)}")
        confidence -= 0.20 * len(missing_fields)
    else:
        checks.append(
            CheckResult("required_fields", True, "info", "All core fields extracted.")
        )

    # --- Check 3: SGPA range check ---
    if primary.reported_sgpa is not None:
        if not (0.0 <= primary.reported_sgpa <= 10.0):
            checks.append(
                CheckResult(
                    "sgpa_range",
                    False,
                    "critical",
                    f"Reported SGPA {primary.reported_sgpa} outside [0, 10].",
                )
            )
            reasons.append("SGPA out of valid [0, 10] range")
            confidence -= 0.45
        else:
            checks.append(
                CheckResult("sgpa_range", True, "info", f"Reported SGPA {primary.reported_sgpa:.2f} in valid range.")
            )

    # --- Check 4: Deterministic SGPA & credit math invariant ---
    expected_sgpa, expected_credits, has_fail = compute_expected_sgpa(primary)
    if expected_sgpa is not None and primary.reported_sgpa is not None:
        diff = abs(expected_sgpa - primary.reported_sgpa)
        if diff > sgpa_tolerance:
            checks.append(
                CheckResult(
                    "sgpa_math_invariant",
                    False,
                    "critical",
                    f"Reported SGPA {primary.reported_sgpa:.2f} != recomputed {expected_sgpa:.2f} (diff {diff:.2f}).",
                )
            )
            reasons.append(
                f"SGPA mismatch (reported {primary.reported_sgpa:.2f} vs recomputed {expected_sgpa:.2f})"
            )
            confidence -= 0.50
        else:
            checks.append(
                CheckResult(
                    "sgpa_math_invariant",
                    True,
                    "info",
                    f"SGPA matches recomputed value ({expected_sgpa:.2f}).",
                )
            )
    else:
        checks.append(
            CheckResult(
                "sgpa_math_invariant",
                False,
                "warning",
                "Could not fully recompute SGPA from extracted rows.",
            )
        )
        reasons.append("Incomplete grade/credit rows for math verification")
        confidence -= 0.25

    if expected_credits is not None and primary.reported_total_credits is not None:
        if abs(expected_credits - primary.reported_total_credits) > 0.01:
            checks.append(
                CheckResult(
                    "credits_sum_invariant",
                    False,
                    "critical",
                    f"Reported credits {primary.reported_total_credits} != sum {expected_credits}.",
                )
            )
            reasons.append(
                f"Credit sum mismatch ({primary.reported_total_credits} vs {expected_credits})"
            )
            confidence -= 0.35
        else:
            checks.append(
                CheckResult(
                    "credits_sum_invariant",
                    True,
                    "info",
                    f"Total credits match ({expected_credits}).",
                )
            )

    # --- Check 5: Pass/Fail consistency ---
    if norm_result == "PASS" and has_fail:
        checks.append(
            CheckResult(
                "result_consistency",
                False,
                "critical",
                "Reported result is PASS, but at least one subject has grade F/AB (0 GP).",
            )
        )
        reasons.append("Result contradiction: PASS with failing grade")
        confidence -= 0.50
    elif norm_result == "FAIL" and not has_fail and expected_sgpa is not None and expected_sgpa >= 4.0:
        checks.append(
            CheckResult(
                "result_consistency",
                False,
                "warning",
                "Reported result is FAIL, but no F/AB grades were extracted.",
            )
        )
        reasons.append("Result mismatch: FAIL with no failing subjects")
        confidence -= 0.30
    elif norm_result:
        checks.append(
            CheckResult("result_consistency", True, "info", f"Result '{norm_result}' consistent with grades.")
        )

    # --- Check 6: Cross-prompt agreement (Patram 1.5 self-consistency) ---
    agreement_score: float | None = None
    if secondary is not None:
        agreement_score = compute_agreement(primary, secondary)
        if agreement_score < 0.85:
            checks.append(
                CheckResult(
                    "cross_prompt_agreement",
                    False,
                    "warning" if agreement_score >= 0.5 else "critical",
                    f"Cross-prompt agreement {agreement_score:.2f} below 0.85.",
                )
            )
            reasons.append(f"Low cross-prompt agreement ({agreement_score:.2f})")
            confidence -= (1.0 - agreement_score) * 0.65
        else:
            checks.append(
                CheckResult(
                    "cross_prompt_agreement",
                    True,
                    "info",
                    f"Strong cross-prompt agreement ({agreement_score:.2f}).",
                )
            )

    # --- Check 7: Cropped table re-read agreement ---
    crop_agreement_score: float | None = None
    if cropped is not None:
        crop_agreement_score = compute_agreement(primary, cropped)
        if crop_agreement_score < 0.85:
            checks.append(
                CheckResult(
                    "cropped_reread_agreement",
                    False,
                    "warning" if crop_agreement_score >= 0.5 else "critical",
                    f"Cropped table re-read agreement {crop_agreement_score:.2f} below 0.85.",
                )
            )
            reasons.append(f"Cropped re-read disagreed ({crop_agreement_score:.2f})")
            confidence -= (1.0 - crop_agreement_score) * 0.50
        else:
            checks.append(
                CheckResult(
                    "cropped_reread_agreement",
                    True,
                    "info",
                    f"Cropped table re-read matches ({crop_agreement_score:.2f}).",
                )
            )

    confidence = max(0.0, min(1.0, confidence))
    has_critical_failure = any((not c.passed and c.severity == "critical") for c in checks)

    status: TriageStatus
    if confidence < abstain_threshold:
        status = "abstain"
    elif has_critical_failure or confidence < accept_threshold:
        status = "send_for_review"
    else:
        status = "accept"

    if status == "accept" and not reasons:
        reasons.append("All deterministic checks and agreement signals passed")

    return TriageDecision(
        doc_id=doc_id,
        status=status,
        confidence=confidence,
        predicted_sgpa=primary.reported_sgpa,
        predicted_result=norm_result,
        reasons=reasons,
        checks=checks,
        agreement_score=agreement_score,
        crop_agreement_score=crop_agreement_score,
        extraction=primary.to_dict(),
    )
