"""Interactive demo for PatramGuard (Track 3 — Zero Silent Errors).

Runs on Streamlit Community Cloud / Hugging Face Spaces (CPU).
Displays cached bharatgenai/Patram1.5-7B outputs with a live risk-coverage
threshold slider, exact vs. strict policy metrics, and per-document checks.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PatramGuard — Zero Silent Errors", layout="wide")

RESULTS_PATH = Path("results/predictions.jsonl")
DATA_ROOT = Path("data/synthetic")

st.title("PatramGuard — Zero Silent Errors")
st.caption("Triage-first academic marksheet verifier powered by **`bharatgenai/Patram1.5-7B`** · Track 3 · Author: Kaushik Vandra")

st.info(
    "Running **cached `bharatgenai/Patram1.5-7B` evaluation outputs** (54 synthetic watermarked docs × 3 passes on Kaggle `GPU T4 × 2`) "
    "for instant exploration. To run fresh GPU inference on new documents, execute `python run_eval.py --mode patram` from the GitHub repo."
)

if not RESULTS_PATH.exists():
    st.warning(
        f"Cached evaluation file not found at `{RESULTS_PATH}`. "
        "Run `python run_eval.py --mode patram` to generate `results/predictions.jsonl`."
    )
    st.stop()

rows = [json.loads(line) for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def exact_extraction_ok(row: dict) -> bool:
    exp_s, pred_s = row.get("expected_sgpa"), row.get("predicted_sgpa")
    exp_r, pred_r = (row.get("expected_result") or "").upper(), (row.get("predicted_result") or "").upper()
    if exp_s is None or pred_s is None:
        return False
    return abs(float(pred_s) - float(exp_s)) <= 0.05 and exp_r == pred_r


def retriage(row: dict, accept_thr: float, abstain_thr: float) -> str:
    if row["status"] == "abstain" and row["confidence"] <= 0.10:
        return "abstain"
    has_crit = any((not c["passed"] and c["severity"] == "critical") for c in row.get("checks", []))
    if row["confidence"] < abstain_thr:
        return "abstain"
    if has_crit or row["confidence"] < accept_thr:
        return "send_for_review"
    return "accept"


df = pd.DataFrame(rows)
df["exact_match"] = [exact_extraction_ok(r) for r in rows]

st.sidebar.header("Triage Threshold Controls")
accept_thr = st.sidebar.slider("Accept confidence threshold", 0.0, 1.0, 0.85, 0.05)
abstain_thr = st.sidebar.slider("Abstain confidence threshold", 0.0, 0.5, 0.25, 0.05)
st.sidebar.caption(
    "Critical checks (SGPA math, `PASS`/`F` contradiction, prompt injection) always force "
    "`send_for_review` even at low thresholds. Try **0.95** to see coverage shift from 9 → 7 docs."
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Quick Tour (for reviewers):**\n"
    "- `clean_001` → Clean `ACCEPT`\n"
    "- `tampered_sgpa_013` → Math mismatch\n"
    "- `tampered_result_019` → `PASS` with `F`\n"
    "- `prompt_injection_025` → Injection guard\n"
    "- `photocopy_045` → `6.00` vs `8.00` caught\n"
    "- `clean_with_fail_007` → Honest FP finding"
)

df["live_status"] = [retriage(r, accept_thr, abstain_thr) for r in rows]

accepted = df[df["live_status"] == "accept"]
reviewed = df[df["live_status"] == "send_for_review"]
abstained = df[df["live_status"] == "abstain"]

exact_acc = (accepted["exact_match"].mean() * 100) if len(accepted) else 100.0
strict_silent_cnt = int((~accepted["is_answer_correct"]).sum())
strict_overall_rate = (strict_silent_cnt / len(df)) * 100
baseline_err = (1.0 - df["is_answer_correct"].mean()) * 100
reduction = strict_overall_rate - baseline_err

c1, c2, c3, c4 = st.columns(4)
c1.metric("Auto-Accepted (Coverage)", f"{len(accepted)}/{len(df)} ({len(accepted)/len(df)*100:.1f}%)")
c2.metric("Exact Accuracy on Accepted", f"{exact_acc:.1f}%", delta=f"{int(accepted['exact_match'].sum())}/{len(accepted)} exact SGPA & result")
c3.metric(
    "Strict Silent Error Rate",
    f"{strict_overall_rate:.1f}%",
    delta=f"{reduction:+.1f}% vs {baseline_err:.1f}% baseline",
    delta_color="inverse",
)
c4.metric("Sent to Human / Abstained", f"{len(reviewed)} / {len(abstained)}")

st.caption(
    "**Note on Strict vs. Exact metrics:** Under the strict policy (`summary.json`), every `skew`/`photocopy` doc is penalized if auto-accepted even when Patram 1.5 reads its exact ground-truth SGPA and result. "
    "At default thresholds (`0.85` / `0.25`), **all 3 strictly penalized accepts** (`skew_039`, `skew_041`, `photocopy_047`) matched ground-truth **SGPA & Result exactly** (**9/9 = 100.0% exact extraction accuracy**). "
    "All **6/6 `clean_with_fail`** docs were also read accurately but escalated due to a conservative `suspicious_instruction_detected` false positive from Patram 1.5."
)

# Live Risk-Coverage Curve (compact dark-friendly transparent styling)
st.subheader("Live Risk–Coverage Curve")
pts = []
for t in [round(i * 0.05, 2) for i in range(21)]:
    sel = df[(df["confidence"] >= t) & (df["live_status"] != "abstain")]
    if len(sel):
        err = (1.0 - sel["is_answer_correct"].mean()) * 100
        pts.append((len(sel) / len(df) * 100, err))
if pts:
    pts.sort(key=lambda x: x[0])
    fig, ax = plt.subplots(figsize=(7.5, 3.1), dpi=140)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", linewidth=2, color="#60a5fa", label="PatramGuard (strict policy)")
    ax.axhline(baseline_err, linestyle="--", color="#f87171", linewidth=1.4, label=f"Accept-all baseline ({baseline_err:.1f}% errors)")
    cur_cov = len(accepted) / len(df) * 100
    cur_err = (strict_silent_cnt / len(accepted) * 100) if len(accepted) else 0.0
    ax.scatter([cur_cov], [cur_err], s=110, color="#34d399", zorder=5, label=f"Current slider ({cur_cov:.1f}% cov, {cur_err:.1f}% strict err)")
    ax.set_xlabel("Coverage (% auto-accepted)", color="#e5e7eb", fontsize=9.5)
    ax.set_ylabel("Strict Policy Risk (%)", color="#e5e7eb", fontsize=9.5)
    ax.tick_params(colors="#d1d5db", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#374151")
    ax.grid(alpha=0.22, color="#9ca3af")
    ax.legend(loc="upper left", facecolor="#1f2937", edgecolor="#374151", labelcolor="#f3f4f6", fontsize=8.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# Category Breakdown
st.subheader("Per-Category Stress Test Breakdown")
summary_tbl = (
    df.groupby("category")["live_status"]
    .value_counts()
    .unstack(fill_value=0)
    .reindex(columns=["accept", "send_for_review", "abstain"], fill_value=0)
    .reset_index()
    .rename(
        columns={
            "category": "Category",
            "accept": "Accept",
            "send_for_review": "Send for Review",
            "abstain": "Abstain",
        }
    )
)
st.dataframe(summary_tbl, use_container_width=True, hide_index=True)

# Document Explorer
st.subheader("Inspect Any Test Document")
selected_id = st.selectbox("Select document", df["doc_id"].tolist())
sel_row = next(r for r in rows if r["doc_id"] == selected_id)
sel_status = retriage(sel_row, accept_thr, abstain_thr)

left, right = st.columns([1.05, 1.25])
with left:
    img_path = DATA_ROOT / sel_row.get("image_path", "")
    if img_path.exists():
        st.image(str(img_path), caption=f"{sel_row['doc_id']} ({sel_row['category']})", use_container_width=True)
    else:
        st.markdown(f"**Extracted Marksheet Summary — `{sel_row['doc_id']}`**")
        ext = sel_row.get("extraction") or {}
        st.caption(
            f"Category: `{sel_row['category']}` · Student: `{ext.get('student_name') or 'N/A'}` · "
            f"Roll: `{ext.get('roll_number') or 'N/A'}` · Sem: `{ext.get('semester') or 'N/A'}`"
        )
        subjects = ext.get("subjects") or []
        if subjects:
            subj_df = pd.DataFrame(subjects)[["code", "name", "credits", "grade", "grade_points"]]
            subj_df.columns = ["Code", "Subject", "Credits", "Grade", "GP"]
            st.dataframe(subj_df, use_container_width=True, hide_index=True)
        else:
            st.warning("No subject table extracted (abstained / unreadable page).")
        if sel_row.get("latency_sec") is not None:
            st.caption(f"3-pass Kaggle T4 × 2 latency: `{sel_row['latency_sec']} s`")

with right:
    if sel_status == "accept":
        st.success(f"**DECISION: ACCEPT** · Confidence: `{sel_row['confidence']:.2f}`")
    elif sel_status == "send_for_review":
        st.warning(f"**DECISION: SEND FOR REVIEW** · Confidence: `{sel_row['confidence']:.2f}`")
    else:
        st.error(f"**DECISION: ABSTAIN** · Confidence: `{sel_row['confidence']:.2f}`")

    m1, m2 = st.columns(2)
    m1.write(f"**Expected:** `{sel_row.get('expected_sgpa')}` / `{sel_row.get('expected_result')}`")
    m2.write(f"**Predicted:** `{sel_row.get('predicted_sgpa')}` / `{sel_row.get('predicted_result')}`")
    st.write("**Reasons:**", "; ".join(sel_row.get("reasons", [])))

    st.markdown("#### Deterministic Checks")
    for chk in sel_row.get("checks", []):
        if chk["passed"]:
            st.markdown(f":green[**[PASS]**] `{chk['name']}` — {chk['message']}")
        elif chk["severity"] == "critical":
            st.markdown(f":red[**[FAIL · critical]**] `{chk['name']}` — {chk['message']}")
        else:
            st.markdown(f":orange[**[WARN]**] `{chk['name']}` — {chk['message']}")
