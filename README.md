**English** | [繁體中文](README.zh-TW.md)

# KKBox Subscription Churn Prediction & Retention Decision System

> **969,000 subscribers expire this month, and the retention budget only covers a small fraction. Who should receive the offer?**

**[▶ Live Demo](https://ml-kkbox.onrender.com)** · [API Docs](https://ml-kkbox.onrender.com/docs) · [Full Findings](FINDINGS.md) · [Model Card](MODEL_CARD.md)

---

## Problem Statement

Each month, 969,000 KKBox subscribers reach renewal, and roughly 9% churn. Retention offers cost money (1 free month = NT$150), so targeting everyone guarantees a loss — most users would have renewed anyway.

The real business question is not *"Who will churn?"* but **"Who is worth targeting?"**

| Deliverable | Verified Result |
|---|---|
| **Churn Probability** — 0–1 score per expiring subscriber | Out-of-time Log Loss **0.17921**, beating the constant baseline by **41.2%** |
| **Target List** — Threshold derived from business assumptions | Selected **37,174 / 969,000** users (3.83%), 83.3% precision, projected net gain **NT$3.3M / month** |
| **Reason Codes** — Up to 3 human-readable reasons per user | Per-user TreeSHAP attribution with row-wise additivity verification; 48,853 users and 145,796 candidate reasons fully auditable |

The Live Demo, `/predict` responses, and the reported `0.17921` metric all come from the exact same artifact (`catboost_lead7d`). The Kaggle submission uses a separate fixed-cutoff artifact because the competition evaluates at a different timestamp — every API response includes `cutoff_definition` and `deployable` to make the scoring window explicit.

**Dataset:** [WSDM – KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge) (WSDM Cup 2018) · **Metric:** Log Loss

---

## Live Demo: Who Gets the Retention Offer?

[![Live Demo: Retention Targeting for Expiring Subscribers](reports/figures/demo.gif)](https://ml-kkbox.onrender.com)

Click the image to open the live service. Submit an expiring subscriber to compute churn probability, targeting decision, expected net gain, and up to three reason codes in real time.

---

## Tech Stack & Design Rationale

| Component | Choice | Evidence-Backed Rationale |
|---|---|---|
| **Data Processing** | Polars lazy execution | `user_logs` contains 410M rows (31.9 GB), which OOMs pandas. Predicate pushdown filters dates at scan time, aggregating to 69M rows (2.20 GiB) in 32 seconds. |
| **Modeling** | CatBoost (vs. LightGBM / XGBoost) | On identical features and splits, CatBoost wins by **2.16%** (`7.69σ`, measured paired `σ = 0.00044`); reverse validation (Mar→Feb) and 8-seed paired runs (8:0) confirm the gain is real, justifying the 21x slower training time. |
| **Features** | 61 features (23 transaction + 38 listening) | Group ablation studies measured incremental lift for every group. The 38 listening features contribute only 1.38%; every retained group is backed by data rather than intuition. |
| **Explainability** | CatBoost native TreeSHAP | Top-3 reason codes per user, semantically grouped to avoid repeating the same signal, with row-level additivity checks. |
| **Decision Layer** | Expected net gain curve + threshold `p* = C_offer / (r_save × LTV)` | Translates probabilities into actions without peeking at labels; lands within NT$177 (0.005%) of the empirical optimum. |
| **Serving** | FastAPI + Docker (Render) | Live `POST /predict` (single) and `POST /predict/batch` endpoints computing probabilities and reason codes on demand. |
| **Monitoring** | PSI feature & score drift | Since post-deployment labels are delayed, PSI is the primary live signal. Thresholds are calibrated against an empirical noise floor, with explicit blind spots documented (see Highlight #6). |
| **Experiment Tracking** | MLflow | Logs parameters, metrics, and model versions for every training run (`make mlflow`). |
| **Engineering Quality** | 385 pytest tests · ruff · GitHub Actions | CI enforces 299 pure-logic tests with **zero skips** — preventing false-green pipelines when raw data is absent. |

---

## Architecture

Four layers transform 34 GB of raw files into a live targeting service. The red gate enforces leakage prevention.

```mermaid
%%{init:{'flowchart':{'rankSpacing':28,'nodeSpacing':22,'padding':6,'subGraphTitleMargin':{'top':2,'bottom':2}}}}%%
flowchart TD
    subgraph SRC["① Raw Data · 34 GB · Excluded from Git per Competition Rules"]
        direction LR
        T["transactions + v2<br/>22.98M rows"]
        L["user_logs + v2<br/>410M rows · 31.9 GB"]
        M["members_v3<br/>6.77M rows"]
        Y["train / train_v2<br/>is_churn labels"]
    end

    subgraph ETL["② Data Layer · Polars Lazy Execution"]
        direction LR
        CUT["🔒 as-of Cutoff<br/>date ≤ cutoff"]
        AGG["Aggregate per User<br/>410M → 69M rows · 32s"]
        FEAT["61 Features<br/>23 Txn + 38 Logs"]
    end

    subgraph MODEL["③ Model Layer · Out-of-Time Validation Feb → Mar"]
        direction LR
        CMP["3-Way Benchmark<br/>CatBoost 8:0 Paired Seeds"]
        T7["7-Day Lead Retrain<br/>0.17921 · Production Artifact"]
    end

    subgraph OUT["④ Decision Layer · Probabilities to Actions"]
        direction LR
        ROI["Expected Net Gain<br/>Optimal Top 3.83%"]
        SHAP["SHAP Reason Codes<br/>Top-3 per User"]
        DRIFT["PSI Drift Monitor<br/>Stable ≠ Accurate"]
    end

    API["🚀 FastAPI · Docker · ml-kkbox.onrender.com<br/>Visual UI / POST /predict / Swagger Docs"]

    T --> CUT
    L --> CUT
    M --> AGG
    CUT --> AGG --> FEAT
    Y --> CMP
    FEAT --> CMP --> T7
    T7 --> ROI
    T7 --> SHAP
    T7 --> DRIFT
    ROI --> API
    SHAP --> API
    DRIFT --> API

    classDef lvSrc fill:#f8fafc,stroke:#94a3b8,color:#334155
    classDef lvEtl fill:#eff6ff,stroke:#3b82f6,color:#1e3a5f
    classDef lvMdl fill:#f5f3ff,stroke:#8b5cf6,color:#3b0764
    classDef lvDec fill:#fff7ed,stroke:#f97316,color:#7c2d12
    classDef lvGate fill:#fee2e2,stroke:#dc2626,stroke-width:3px,color:#7f1d1d
    classDef lvLive fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class T,L,M,Y lvSrc
    class AGG,FEAT lvEtl
    class CMP,T7 lvMdl
    class ROI,SHAP,DRIFT lvDec
    class CUT lvGate
    class API lvLive
```

The `as-of` cutoff is the most critical guard in the system. Churn is defined by whether a new transaction occurs within 30 days after expiration, and those 30 days exist in the raw files. Every feature is strictly computed from events occurring at or before the cutoff timestamp.

`src/` is organized into six modules (`data`, `features`, `models`, `evaluation`, `explainability`, `serving`), backed by 22 `scripts/` entry points.

---

## Engineering Highlights

1. **Eight Anti-Leakage Red Lines — Each Enforced by Negative Tests:** Every red line has a dedicated test that feeds violating data and asserts an exception. This caught and fixed 7 leakage risks during M3, followed by a second audit verifying the guards hold.
2. **Deterministic Baseline Rebuild:** Nondeterministic cohort row ordering previously introduced a `0.7σ` noise floor. Fixing it lifted CatBoost's advantage from `2.83σ` to `7.69σ` (reversing the earlier M3 conclusion) and cut listening-feature lift from `2.93%` to `1.38%`. `make verify-rebuild` confirms bit-identical rebuilds.
3. **7-Day Lead-Time Scoring for Production:** Retention offers must be sent before expiration. Retraining at `expiration - 7 days` removes same-day renewal/cancellation signals, yielding out-of-time Log Loss `0.17921` (`make lead-time`). This is the exact model powering the API and Demo.
4. **Business-Derived Threshold Instead of Arbitrary Top-K:** `p* = C_offer / (r_save × LTV)` uses zero labels and lands within NT$177 (0.005%) of the empirical maximum. Sensitivity heatmaps explicitly show the impact if the assumed save rate (`r_save = 0.15`) shifts.
5. **Segmented Evaluation Across Three Cohorts:** Long-term subscribers churn at `5.87%`, while first-time expiring users churn at `39.84%` (a 6.8x gap). Every evaluation reports metrics across all three cohorts rather than hiding disparities behind a single aggregate score.
6. **Drift Monitoring with Explicit Boundaries:** Empirical noise floors were measured by splitting the reference window randomly. Score PSI of `0.0254` was 344x above the noise floor yet still below conventional "stable" thresholds — while the actual base rate shifted by `39.9%`. `MODEL_CARD.md` explicitly documents that PSI only tracks distribution shift, not concept drift.
7. **Three-Gate Artifact Verification:** Model weights, feature order, and business assumptions are bundled into a single artifact verified on load via hash, column fingerprint, and schema version (zero tolerance).
8. **Meaningful CI Without Raw Data:** Because raw competition data is excluded from Git, CI splits into two tracks: 299 pure-logic tests enforced with **zero skips**, plus a full-suite collection check to catch import errors.

---

## Quick Start

```bash
pip install uv && make setup                       # Set up environment (Python 3.12)
cp configs/paths.example.yaml configs/paths.yaml   # Configure local data paths
make data                                          # Download competition data (excluded from repo)
make test                                          # 385 passed · 0 skipped (~85s)
make train                                         # Train + MLflow tracking
make artifact-t7 && make serve                     # Export production model & serve at 127.0.0.1:8000
```

Run `make help` for all 34 targets and 22 script entry points (EDA to Kaggle submission). Runtime benchmarks are in [FINDINGS.md](FINDINGS.md).

---

## Documentation

| Document | Contents |
|---|---|
| [SPEC.md](SPEC.md) | Data contracts, validation strategy, and the 8 anti-leakage red lines |
| [MODEL_CARD.md](MODEL_CARD.md) | Intended use, 5 prohibited uses, calibration reliability, fairness gaps, monitoring & retraining |
| [FINDINGS.md](FINDINGS.md) | Full experiment logs: feature ablation, model benchmarks, leakage audits, decision-layer derivation |
| [reports/figures/](reports/figures) | 18 figures: EDA, calibration, expected net gain curves, sensitivity heatmaps, reason codes, PSI drift |

**Scope & Limitations:** This model predicts churn probability to prioritize outreach; it **does not claim causal uplift** (which requires uplift modeling and A/B testing). It must not be used for differential pricing or discriminatory treatment — demographic fields (`gender_code`, `bd_clean`, `city`) are included without a completed group fairness audit. See [MODEL_CARD.md](MODEL_CARD.md) for full constraints.

---

## License

Code is licensed under the [MIT License](LICENSE). Dataset © KKBOX Group, used under the [WSDM Cup 2018 Competition Rules](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/rules) and not redistributed in this repository.
