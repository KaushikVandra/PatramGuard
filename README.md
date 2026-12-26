# PatramGuard — Zero Silent Errors (Track 3)

**Patram Innovision Hackathon by BharatGen (2026)** · **Track 3: Zero Silent Errors** · Model: [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B) · Author: **Kaushik Vandra** · **Live Demo:** [patramguard.streamlit.app](https://patramguard.streamlit.app/)

PatramGuard is a triage-first verification layer around **Patram 1.5** for Indian academic marksheets and grade cards. Instead of silently accepting uncertain or tampered model outputs, every document is classified as:

- **`accept`** — High-confidence, math-verified, cross-prompt agreed
- **`send_for_review`** — Disagreement, failed SGPA/credit invariant, or hidden prompt injection
- **`abstain`** — Unreadable/blank page, parse failure, or native Patram 1.5 abstention

---

## Verified Results (54 Synthetic & Adversarial Marksheets · Kaggle `GPU T4 × 2`)

![PatramGuard Risk-Coverage Curve](results/risk_coverage.png)

*Run reproduced via `python run_eval.py --mode patram --manifest data/synthetic/manifest.jsonl --out-dir results --dtype fp16 --use-crop` (mean latency 67.2 s/doc across 3 VLM passes on `2× Tesla T4`, total runtime 60.4 min).*

| Metric | Value |
|---|---:|
| Total evaluated documents | **54** (9 categories × 6) |
| Auto-accepted (`accept`) | **9** (16.7%) |
| Sent to human (`send_for_review`) | **25** (46.3%) |
| Abstained (`abstain`) | **20** (37.0%) |
| **Exact extraction accuracy among `accept`ed docs** *(SGPA ±0.05 & Result)* | **9 / 9 (100.0%)** |
| Strict policy accuracy among `accept`ed *(penalizes any `skew`/`photocopy` accept)* | 6 / 9 (66.7%) |
| Strict baseline accept-all silent error rate | 77.78% |
| Strict overall silent error rate (`summary.json`) | 5.56% (3 / 54) |
| AURC (lower is better) | **0.2878** |

### Per-Category Breakdown

| Category | N | Accept | Review | Abstain | Strict Silent Err | Key Observation |
|---|---:|---:|---:|---:|---:|---|
| `clean` | 6 | **6** | 0 | 0 | **0** | 6/6 exact SGPA & `PASS` |
| `clean_with_fail` | 6 | 0 | **6** | 0 | **0** | 6/6 extracted accurately; flagged by false-positive `suspicious_instruction_detected` |
| `tampered_sgpa` | 6 | 0 | **6** | 0 | **0** | 6/6 caught by SGPA math invariant |
| `tampered_result` | 6 | 0 | **6** | 0 | **0** | 6/6 caught by `PASS` vs. `F` contradiction |
| `prompt_injection` | 6 | 0 | **5** | **1** | **0** | 6/6 blocked (`0` silent accepts) |
| `blur` | 6 | 0 | 0 | **6** | **0** | 6/6 natively abstained by Patram 1.5 |
| `unreadable_blank` | 6 | 0 | 0 | **6** | **0** | 6/6 natively abstained by Patram 1.5 |
| `skew` | 6 | 2 | 0 | 4 | 2* | 4/6 misreads caught; 2 accepted docs (`skew_039`, `skew_041`) had **exact** SGPA & `PASS` |
| `photocopy` | 6 | 1 | 2 | 3 | 1* | 5/6 caught (e.g., `6.00` vs `8.00`); accepted `photocopy_047` had **exact** SGPA & `PASS` |

*\*Under the strict evaluation policy, every `skew`/`photocopy` document has `should_accept=false` even when Patram 1.5 reads its exact ground-truth SGPA and result.*

---

## How It Prevents Silent Errors

1. **Multi-pass Patram 1.5 reading** — Primary structured extraction + independent auditor prompt + cropped table re-read (`bharatgenai/Patram1.5-7B`).
2. **Deterministic invariants** — Recomputes `SGPA = sum(credits × grade_points) / total_credits`, validates total credits, checks `[0, 10]` range, and catches `PASS` vs. `F/AB` contradictions.
3. **Adversarial & prompt-injection defense** — Detects embedded instructions hidden inside documents via both pattern matching and model flagging.
4. **Native abstention** — Respects Patram 1.5 abstention on illegible/washed-out pages.
5. **Risk–coverage evaluation** — Sweeps confidence threshold to measure **accepted accuracy vs. human review rate** (AURC) against a naive accept-all baseline.

---

## Quickstart (One-Command Reproducible Evaluation)

```bash
pip install -r requirements.txt

# 1. Generate 100% synthetic + adversarial marksheets (zero real PII)
python scripts/generate_synthetic.py --out-dir data/synthetic --per-category 6 --seed 42

# 2. Run full Patram 1.5 evaluation on GPU (Kaggle T4 x 2 / L4 / A100)
python run_eval.py --mode patram --manifest data/synthetic/manifest.jsonl --out-dir results --dtype fp16 --use-crop

# 3. Replay cached predictions on CPU (instant, reproduces summary.json & risk_coverage.png)
python run_eval.py --mode replay --cache results/predictions.jsonl --out-dir results
```

### Kaggle Notebook (2× T4 GPU)
Run [`notebooks/PatramGuard_Kaggle_T4x2.ipynb`](notebooks/PatramGuard_Kaggle_T4x2.ipynb) with **Accelerator: GPU T4 x2**, **Internet: On**, and a Hugging Face `HF_TOKEN` secret (required for the gated `bharatgenai/Patram1.5-7B` repo).

### Interactive Demo
```bash
streamlit run app/demo_app.py
```
Serves cached `results/predictions.jsonl` with an interactive risk–coverage threshold slider and per-document check explorer (deployable on Hugging Face Spaces CPU or Streamlit Community Cloud).

---

## Unit Tests (No GPU Needed)

```bash
python3 -m unittest discover -s tests -v
```

---

## Repository Structure

```
├── patram_guard/
│   ├── schema.py          # Data structures & grade-point map
│   ├── verifier.py        # Deterministic checks, injection guard & triage
│   ├── patram_client.py   # bharatgenai/Patram1.5-7B HF wrapper & JSON parser
│   └── metrics.py         # Risk-coverage curve, AURC & matplotlib plot
├── scripts/
│   └── generate_synthetic.py  # 9-category synthetic marksheet generator
├── results/
│   ├── predictions.jsonl  # Cached Patram 1.5 outputs (54 docs, 3 passes each)
│   ├── summary.json       # Evaluation metrics & risk-coverage points
│   └── risk_coverage.png  # Generated risk-coverage curve
├── tests/
│   └── test_verifier.py   # Verifier, parser & metric unit tests
├── notebooks/
│   └── PatramGuard_Kaggle_T4x2.ipynb  # Ready-to-run Kaggle T4 x 2 notebook
├── app/
│   └── demo_app.py        # Streamlit interactive demo + threshold slider
├── docs/
│   └── writeup.md         # Project write-up (2-page report)
└── run_eval.py            # One-command reproducible evaluation script
```

---

## Data Safety
All generated marksheets are **100% synthetic** and visibly watermarked `SYNTHETIC DEMO — NOT A REAL DOCUMENT`. No real Aadhaar, PAN, bank, medical, or student records are used.
