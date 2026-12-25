"""Free always-online interactive demo for PatramGuard (Track 3).

Runs on Hugging Face Spaces (CPU) or Streamlit Community Cloud at ₹0/month.
Transparently displays cached Patram 1.5 outputs with a live risk-coverage
threshold slider and document-level deterministic check explorer.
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

st.title("PatramGuard — Zero Silent Errors (Track 3)")
st.info(
    "Interactive explorer running **cached `bharatgenai/Patram1.5-7B` outputs** so this demo stays live 24/7 at **₹0 hosting cost**. "
    "To reproduce fresh GPU inference on any image, run `python run_eval.py --mode patram` from the public GitHub repo (or use the Kaggle T4 × 2 notebook)."
)

if not RESULTS_PATH.exists():
    st.warning(
        f"No cached results found at `{RESULTS_PATH}` yet. "
        "Run the Kaggle notebook (`notebooks/PatramGuard_Kaggle_T4x2.ipynb`) or `python run_eval.py --mode patram`, "
        "then place `predictions.jsonl` inside `results/`."
    )
    st.stop()

rows = [json.loads(line) for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
df = pd.DataFrame(rows)

st.sidebar.header("Triage Threshold Controls")
accept_thr = st.sidebar.slider("Accept confidence threshold", 0.0, 1.0, 0.85, 0.05)
abstain_thr = st.sidebar.slider("Abstain confidence threshold", 0.0, 0.5, 0.25, 0.05)


def retriage(row: dict) -> str:
    if row["status"] == "abstain" and row["confidence"] <= 0.10:
        return "abstain"
    has_crit = any((not c["passed"] and c["severity"] == "critical") for c in row.get("checks", []))
    if row["confidence"] < abstain_thr:
        return "abstain"
    if has_crit or row["confidence"] < accept_thr:
        return "send_for_review"
    return "accept"


df["live_status"] = [retriage(r) for r in rows]

accepted = df[df["live_status"] == "accept"]
reviewed = df[df["live_status"] == "send_for_review"]
abstained = df[df["live_status"] == "abstain"]
silent_errors = accepted[~accepted["is_answer_correct"]]

acc_accepted = (accepted["is_answer_correct"].mean() * 100) if len(accepted) else 100.0
baseline_err = (1.0 - df["is_answer_correct"].mean()) * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Auto-Accepted (Coverage)", f"{len(accepted)}/{len(df)} ({len(accepted)/len(df)*100:.1f}%)")
c2.metric("Accuracy Among Accepted", f"{acc_accepted:.1f}%")
c3.metric("Silent Errors (Accepted Wrong)", f"{len(silent_errors)}", delta=f"vs {baseline_err:.1f}% baseline", delta_color="inverse")
c4.metric("Sent to Human / Abstained", f"{len(reviewed)} / {len(abstained)}")

# Live Risk-Coverage Curve
st.subheader("Live Risk–Coverage Curve")
pts = []
for t in [round(i * 0.05, 2) for i in range(21)]:
    sel = df[(df["confidence"] >= t) & (df["live_status"] != "abstain")]
    if len(sel):
        err = (1.0 - sel["is_answer_correct"].mean()) * 100
        pts.append((len(sel) / len(df) * 100, err))
if pts:
    pts.sort(key=lambda x: x[0])
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=130)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color="#1d4ed8", label="PatramGuard")
    ax.axhline(baseline_err, linestyle="--", color="#dc2626", label=f"Accept-all baseline ({baseline_err:.1f}% errors)")
    ax.scatter(
        [len(accepted) / len(df) * 100],
        [(len(silent_errors) / len(accepted) * 100) if len(accepted) else 0.0],
        s=110,
        color="#16a34a",
        zorder=5,
        label="Current slider point",
    )
    ax.set_xlabel("Coverage (% auto-accepted)")
    ax.set_ylabel("Risk (% wrong among accepted)")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)

# Category Breakdown
st.subheader("Per-Category Stress Test Breakdown")
summary_tbl = (
    df.groupby("category")["live_status"]
    .value_counts()
    .unstack(fill_value=0)
    .reset_index()
)
st.dataframe(summary_tbl, use_container_width=True)

# Document Explorer
st.subheader("Inspect Any Test Document")
selected_id = st.selectbox("Select document", df["doc_id"].tolist())
sel_row = next(r for r in rows if r["doc_id"] == selected_id)
sel_status = retriage(sel_row)

left, right = st.columns([1, 1.2])
with left:
    img_path = DATA_ROOT / sel_row.get("image_path", "")
    if img_path.exists():
        st.image(str(img_path), caption=f"{sel_row['doc_id']} ({sel_row['category']})", use_container_width=True)
    else:
        st.write(f"Image preview not bundled: `{img_path}`")
with right:
    badge = {"accept": "ACCEPT", "send_for_review": "SEND FOR REVIEW", "abstain": "ABSTAIN"}[sel_status]
    st.markdown(f"### Decision: **{badge}** (confidence: `{sel_row['confidence']:.2f}`)")
    st.write(f"**Expected SGPA / Result:** `{sel_row.get('expected_sgpa')}` / `{sel_row.get('expected_result')}`")
    st.write(f"**Predicted SGPA / Result:** `{sel_row.get('predicted_sgpa')}` / `{sel_row.get('predicted_result')}`")
    st.write("**Reasons:**", "; ".join(sel_row.get("reasons", [])))
    st.markdown("#### Deterministic Checks")
    for chk in sel_row.get("checks", []):
        icon = "PASS" if chk["passed"] else f"FAIL ({chk['severity']})"
        st.write(f"- **[{icon}] `{chk['name']}`**: {chk['message']}")
