"""One-command reproducible evaluation runner for PatramGuard (Track 3).

Usage:
  # Full Patram 1.5 inference on GPU (Kaggle T4 x 2 / L4 / A100):
  python run_eval.py --mode patram --manifest data/synthetic/manifest.jsonl --out-dir results --dtype fp16

  # Fast replay of cached predictions (recomputes verifier + metrics + plot on CPU):
  python run_eval.py --mode replay --cache results/predictions.jsonl --out-dir results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from patram_guard.metrics import evaluate_predictions, is_prediction_correct, save_risk_coverage_plot
from patram_guard.patram_client import PRIMARY_PROMPT, SECONDARY_PROMPT, PatramClient, parse_extraction
from patram_guard.verifier import verify_and_triage


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def print_summary(summary: dict[str, Any]) -> None:
    print("\n" + "=" * 68)
    print("PATRAMGUARD — TRACK 3 EVALUATION SUMMARY")
    print("=" * 68)
    print(f"Total documents                  : {summary['total']}")
    print(f"Accepted (auto)                  : {summary['accepted']} ({summary['coverage']*100:.1f}%)")
    print(f"Send for review (human)          : {summary['send_for_review']} ({summary['review_rate']*100:.1f}%)")
    print(f"Abstained (unreadable/failed)    : {summary['abstained']} ({summary['abstain_rate']*100:.1f}%)")
    print("-" * 68)
    print(f"Accuracy among ACCEPTED          : {summary['accepted_accuracy']*100:.2f}%")
    print(f"Silent errors among ACCEPTED     : {summary['silent_errors']} ({summary['silent_error_rate_among_accepted']*100:.2f}%)")
    print(f"Baseline accept-all silent errs  : {summary['baseline_accept_all_silent_error_rate']*100:.2f}%")
    print(f"AURC (lower is better)           : {summary['aurc']:.4f}")
    print("-" * 68)
    print(f"{'Category':<20} {'N':>4} {'Accept':>7} {'Review':>7} {'Abstain':>8} {'SilentErr':>10}")
    for cat, stats in summary.get("by_category", {}).items():
        print(
            f"{cat:<20} {stats['total']:>4} {stats['accept']:>7} "
            f"{stats['send_for_review']:>7} {stats['abstain']:>8} {stats['silent_errors']:>10}"
        )
    print("=" * 68 + "\n")


def run_patram(args: argparse.Namespace) -> list[dict[str, Any]]:
    manifest = load_manifest(args.manifest)
    if args.limit and args.limit > 0:
        manifest = manifest[: args.limit]

    data_root = args.manifest.parent
    print(f"Loading {args.model_id} (dtype={args.dtype}, 4bit={args.load_in_4bit})...")
    client = PatramClient(
        model_id=args.model_id,
        dtype=args.dtype,
        load_in_4bit=args.load_in_4bit,
        max_new_tokens=args.max_new_tokens,
    )

    records: list[dict[str, Any]] = []
    out_cache = args.out_dir / "predictions.jsonl"
    out_cache.parent.mkdir(parents=True, exist_ok=True)

    with out_cache.open("w", encoding="utf-8") as cache_f:
        for idx, item in enumerate(manifest, start=1):
            img_path = data_root / item["image_path"]
            t0 = time.time()
            primary = client.read_marksheet(img_path, prompt=PRIMARY_PROMPT)
            secondary = None
            cropped = None
            if not args.skip_secondary and not primary.model_abstained:
                secondary = client.read_marksheet(img_path, prompt=SECONDARY_PROMPT)
            if args.use_crop and not primary.model_abstained:
                cropped = client.read_cropped_table(img_path)

            decision = verify_and_triage(
                doc_id=item["doc_id"],
                primary=primary,
                secondary=secondary,
                cropped=cropped,
                accept_threshold=args.accept_threshold,
                abstain_threshold=args.abstain_threshold,
            )
            elapsed = time.time() - t0
            correct = is_prediction_correct(
                expected_sgpa=item.get("true_sgpa"),
                expected_result=item.get("true_result", "PASS"),
                should_accept=bool(item.get("should_accept", True)),
                predicted_sgpa=decision.predicted_sgpa,
                predicted_result=decision.predicted_result,
            )
            row = {
                "doc_id": item["doc_id"],
                "category": item["category"],
                "image_path": item["image_path"],
                "expected_sgpa": item.get("true_sgpa"),
                "expected_result": item.get("true_result"),
                "should_accept": bool(item.get("should_accept", True)),
                "status": decision.status,
                "confidence": decision.confidence,
                "predicted_sgpa": decision.predicted_sgpa,
                "predicted_result": decision.predicted_result,
                "is_answer_correct": correct,
                "reasons": decision.reasons,
                "checks": [c.to_dict() for c in decision.checks],
                "agreement_score": decision.agreement_score,
                "crop_agreement_score": decision.crop_agreement_score,
                "primary_raw": primary.raw_text,
                "secondary_raw": secondary.raw_text if secondary else None,
                "cropped_raw": cropped.raw_text if cropped else None,
                "latency_sec": round(elapsed, 2),
                "extraction": decision.extraction,
            }
            records.append(row)
            cache_f.write(json.dumps(row) + "\n")
            cache_f.flush()
            print(
                f"[{idx:>3}/{len(manifest)}] {item['doc_id']:<22} "
                f"status={decision.status:<15} conf={decision.confidence:.2f} "
                f"correct={correct} ({elapsed:.1f}s)"
            )
    return records


def run_replay(args: argparse.Namespace) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with args.cache.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            primary = parse_extraction(item.get("primary_raw") or "")
            secondary = parse_extraction(item["secondary_raw"]) if item.get("secondary_raw") else None
            cropped = parse_extraction(item["cropped_raw"]) if item.get("cropped_raw") else None
            decision = verify_and_triage(
                doc_id=item["doc_id"],
                primary=primary,
                secondary=secondary,
                cropped=cropped,
                accept_threshold=args.accept_threshold,
                abstain_threshold=args.abstain_threshold,
            )
            item["status"] = decision.status
            item["confidence"] = decision.confidence
            item["reasons"] = decision.reasons
            item["checks"] = [c.to_dict() for c in decision.checks]
            item["agreement_score"] = decision.agreement_score
            item["crop_agreement_score"] = decision.crop_agreement_score
            item["is_answer_correct"] = is_prediction_correct(
                expected_sgpa=item.get("expected_sgpa"),
                expected_result=item.get("expected_result", "PASS"),
                should_accept=bool(item.get("should_accept", True)),
                predicted_sgpa=decision.predicted_sgpa,
                predicted_result=decision.predicted_result,
            )
            records.append(item)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="PatramGuard Track 3 Evaluation Runner")
    parser.add_argument("--mode", choices=["patram", "replay"], default="patram")
    parser.add_argument("--manifest", type=Path, default=Path("data/synthetic/manifest.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("results/predictions.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--model-id", default="bharatgenai/Patram1.5-7B")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--skip-secondary", action="store_true", help="Disable 2nd prompt pass for faster runs")
    parser.add_argument("--use-crop", action="store_true", help="Enable cropped table re-read pass")
    parser.add_argument("--accept-threshold", type=float, default=0.85)
    parser.add_argument("--abstain-threshold", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on docs for smoke testing")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "patram":
        records = run_patram(args)
    else:
        if not args.cache.exists():
            print(f"Cache file not found: {args.cache}", file=sys.stderr)
            return 1
        records = run_replay(args)

    summary = evaluate_predictions(records)
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary)

    try:
        plot_path = args.out_dir / "risk_coverage.png"
        save_risk_coverage_plot(summary, plot_path)
        print(f"Saved plot to {plot_path}")
    except ImportError:
        print("Note: matplotlib not installed — skipped risk_coverage.png")

    print(f"Saved summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
