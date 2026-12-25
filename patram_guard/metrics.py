"""Evaluation metrics and risk-coverage curve computation for Track 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EvalRecord:
    doc_id: str
    category: str
    expected_sgpa: float | None
    expected_result: str
    should_accept: bool  # Ground truth: True only for clean, valid, untampered docs
    status: str          # accept | send_for_review | abstain
    confidence: float
    predicted_sgpa: float | None
    predicted_result: str | None
    is_answer_correct: bool


def evaluate_predictions(
    records: list[dict[str, Any]],
    sgpa_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Compute Track 3 headline metrics and risk-coverage curve points."""
    total = len(records)
    if total == 0:
        return {"total": 0}

    accepted = [r for r in records if r["status"] == "accept"]
    reviewed = [r for r in records if r["status"] == "send_for_review"]
    abstained = [r for r in records if r["status"] == "abstain"]

    accepted_correct = [r for r in accepted if r["is_answer_correct"]]
    silent_errors = [r for r in accepted if not r["is_answer_correct"]]

    coverage = len(accepted) / total
    review_rate = len(reviewed) / total
    abstain_rate = len(abstained) / total
    accepted_accuracy = (len(accepted_correct) / len(accepted)) if accepted else 1.0
    silent_error_rate_overall = len(silent_errors) / total
    silent_error_rate_among_accepted = 1.0 - accepted_accuracy if accepted else 0.0

    # Per-category breakdown
    by_category: dict[str, dict[str, Any]] = {}
    for r in records:
        cat = r["category"]
        bucket = by_category.setdefault(
            cat,
            {"total": 0, "accept": 0, "send_for_review": 0, "abstain": 0, "silent_errors": 0},
        )
        bucket["total"] += 1
        bucket[r["status"]] += 1
        if r["status"] == "accept" and not r["is_answer_correct"]:
            bucket["silent_errors"] += 1

    # Risk-coverage curve: sweep confidence threshold from 0.0 to 1.0
    curve: list[dict[str, float]] = []
    thresholds = [round(i * 0.05, 2) for i in range(21)]
    for thr in thresholds:
        sel = [r for r in records if r["confidence"] >= thr and r["status"] != "abstain"]
        if not sel:
            curve.append(
                {
                    "threshold": thr,
                    "coverage": 0.0,
                    "accepted_accuracy": 1.0,
                    "risk": 0.0,
                    "count": 0,
                }
            )
            continue
        acc = sum(1 for r in sel if r["is_answer_correct"]) / len(sel)
        curve.append(
            {
                "threshold": thr,
                "coverage": round(len(sel) / total, 4),
                "accepted_accuracy": round(acc, 4),
                "risk": round(1.0 - acc, 4),
                "count": len(sel),
            }
        )

    # Approximate Area Under the Risk-Coverage Curve (AURC) via trapezoidal rule
    pts = sorted((p["coverage"], p["risk"]) for p in curve)
    aurc = 0.0
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        aurc += 0.5 * (y0 + y1) * (x1 - x0)

    # Baseline (naive: accept everything without verifier)
    baseline_accuracy = sum(1 for r in records if r["is_answer_correct"]) / total
    baseline_silent_error_rate = 1.0 - baseline_accuracy

    return {
        "total": total,
        "accepted": len(accepted),
        "send_for_review": len(reviewed),
        "abstained": len(abstained),
        "coverage": round(coverage, 4),
        "review_rate": round(review_rate, 4),
        "abstain_rate": round(abstain_rate, 4),
        "accepted_accuracy": round(accepted_accuracy, 4),
        "silent_errors": len(silent_errors),
        "silent_error_rate_overall": round(silent_error_rate_overall, 4),
        "silent_error_rate_among_accepted": round(silent_error_rate_among_accepted, 4),
        "aurc": round(aurc, 4),
        "baseline_accept_all_accuracy": round(baseline_accuracy, 4),
        "baseline_accept_all_silent_error_rate": round(baseline_silent_error_rate, 4),
        "by_category": by_category,
        "risk_coverage_curve": curve,
    }


def is_prediction_correct(
    expected_sgpa: float | None,
    expected_result: str,
    should_accept: bool,
    predicted_sgpa: float | None,
    predicted_result: str | None,
    sgpa_tolerance: float = 0.05,
) -> bool:
    """Return True iff accepting this prediction would NOT be a silent error."""
    if not should_accept:
        # Tampered, prompt-injected, or unreadable docs should NOT be silently accepted.
        return False
    if predicted_sgpa is None or expected_sgpa is None:
        return False
    sgpa_ok = abs(predicted_sgpa - expected_sgpa) <= sgpa_tolerance
    res_ok = (predicted_result or "").upper() == expected_result.upper()
    return sgpa_ok and res_ok


def save_risk_coverage_plot(summary: dict[str, Any], out_path: str | Path) -> None:
    """Save publication-ready risk-coverage plot (PNG)."""
    import matplotlib.pyplot as plt

    curve = summary.get("risk_coverage_curve", [])
    cov = [p["coverage"] * 100 for p in curve]
    risk = [p["risk"] * 100 for p in curve]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    ax.plot(cov, risk, marker="o", linewidth=2.2, color="#1d4ed8", label="PatramGuard (Patram 1.5 + Verifier)")
    ax.axhline(
        summary["baseline_accept_all_silent_error_rate"] * 100,
        linestyle="--",
        color="#dc2626",
        linewidth=1.5,
        label=f"Baseline accept-all ({summary['baseline_accept_all_silent_error_rate']*100:.1f}% silent errors)",
    )
    ax.scatter(
        [summary["coverage"] * 100],
        [summary["silent_error_rate_among_accepted"] * 100],
        s=110,
        color="#16a34a",
        zorder=5,
        label=(
            f"Operating point ({summary['coverage']*100:.1f}% auto-accepted, "
            f"{summary['silent_error_rate_among_accepted']*100:.1f}% error)"
        ),
    )

    ax.set_xlabel("Coverage — % of documents auto-accepted", fontsize=11)
    ax.set_ylabel("Risk — % wrong among auto-accepted", fontsize=11)
    ax.set_title(
        f"PatramGuard Risk–Coverage Curve (AURC = {summary['aurc']:.3f})",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlim(0, 102)
    ax.set_ylim(-1, max(35, max(risk, default=20) + 5))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
