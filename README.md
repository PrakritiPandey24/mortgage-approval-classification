# Classification of Mortgage Approval Outcomes — 2024 HMDA Analysis

[![Dataset](https://img.shields.io/badge/Dataset-FFIEC%20HMDA%202024-b9381f)](https://ffiec.cfpb.gov/data-publication/2024)
[![Cohort](https://img.shields.io/badge/Cohort-N%20%3D%2052%2C558%20(MA)-0f766e)](#dataset--cleaning-pipeline)
[![Best Model](https://img.shields.io/badge/XGBoost-93.64%25%20Acc%20%7C%200.5287%20PR--AUC-1e293b)](#model-performance-holdout-n--10512)
[![GitHub Pages](https://img.shields.io/badge/Portfolio-GitHub%20Pages%20Site-2563eb)](index.html)

An end-to-end exploratory data analysis (EDA), regulatory missingness audit, feature engineering, target-leakage screening, and imbalance-aware machine learning study on **52,558** 2024 Home Mortgage Disclosure Act (HMDA) home-purchase applications in Massachusetts (applicants aged 25–54).

> **Interactive Project Showcase:** Open [`index.html`](index.html) or deploy this repository directly to **GitHub Pages** (`Settings → Pages → Deploy from main branch / root`) for a live, interactive portfolio page with Chart.js visualizations and resume-ready highlights.

---

## Key Highlights & Findings

- **Institutional Class Imbalance (`10.53 : 1`)**: Out of **52,558** regular home-purchase applications (`action_taken` codes 1, 2, 3), **48,000 (91.33%)** were approved and **4,558 (8.67%)** were denied—making accuracy alone misleading (a majority-class dummy baseline gets 91.32%).
- **The Debt-to-Income (DTI) Approval Cliff**: Approval remains **94.2%–95.6%** below 50% DTI, drops to **78.23%** at 50%–60% DTI, and collapses to **13.61%** above 60% DTI (Mann–Whitney `|r_rb| = 0.4088`, `p < 10⁻³⁰⁰`).
- **Regulatory Missingness Taxonomy**: Separated structural `Blank` entries (23.67%), HMDA `NA` codes (6.61%), and statutory EGRRCPA §104(a) `Exempt` markers (0.56%) rather than treating all non-numeric values as generic nulls.
- **Target Leakage Audit (Borrowing-Cost & Post-Decision Fields)**: Explicitly excluded post-underwriting pricing and outcome fields (`interest_rate`, `rate_spread`, `total_loan_costs`, `origination_charges`, `discount_points`, `denial_reason_1..4`, `purchaser_type`, `hoepa_status`, `lei`, `initially_payable_to_institution`) so models rely strictly on application-time underwriting signals.
- **Feature Engineering (`23 → 54` Design Matrix)**: Applied `log(1 + X)` transformations reducing skewness up to **94.26%** and lowering Property Value VIF (`5.30 → 3.56`) and Loan Amount VIF (`4.99 → 2.81`); engineered 5 DTI indicators accounting for **30.82%** of Random Forest MDI and **43.48%** of Mutual Information.
- **Imbalance-Aware Benchmarking**: **XGBoost** achieved the highest accuracy (**93.64%**), Macro-F1 (**0.7302**), Denial F1 (**0.4943**), and Denial PR-AUC (**0.5287** vs. 8.68% prevalence baseline); **Default Random Forest** achieved the highest ROC-AUC (**0.8170**); **Class-Weighted Logistic Regression** achieved the highest Denial Recall (**60.64%**).

---

## Dataset & Cleaning Pipeline

| Stage | Rows Remaining | Notes |
| --- | ---: | --- |
| Initial 2024 HMDA Extraction | 65,238 | `state_code = MA`, `loan_purpose = 1` (Home Purchase), Age `25–54`, 99 raw fields |
| Exact Duplicate Removal | 65,213 | Removed 25 exact duplicate copies |
| Domain-Based Outlier Screening | 65,194 | Excluded 19 records: 13 negative income, 5 CLTV > 200%, 1 loan term = 940 months |
| HMDA FIG Quality Review | 65,192 | Excluded $250M income (`Q606`) & $13.975M withdrawn multifamily (`Q627`) |
| **Analytical Approval Cohort** | **52,558** | Kept `action_taken` ∈ {1, 2, 3}; excluded codes 4–8 (withdrawn, incomplete, purchased, preapprovals) |

---

## Model Performance (Holdout `N = 10,512`)

Evaluated on an 80:20 stratified split (`42,046` train / `10,512` test) with all imputers, reference-coded One-Hot Encoders, scalers, and SMOTE fitted strictly on training data.

| Model Configuration | Accuracy | Macro-F1 | Denial Precision | Denial Recall | Denial F1 | ROC-AUC | Denial PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (default) | 93.03% | 0.6799 | 0.7954 | 0.2643 | 0.3967 | 0.7808 | 0.4575 |
| Logistic Regression (class-weighted) | 80.80% | 0.6206 | 0.2500 | **0.6064** | 0.3540 | 0.7908 | 0.4446 |
| Random Forest (default) | 93.26% | 0.6899 | **0.8372** | 0.2763 | 0.4155 | **0.8170** | 0.5148 |
| Random Forest (class-weighted) | 92.06% | 0.7243 | 0.5527 | 0.4430 | 0.4918 | 0.8151 | 0.5032 |
| SMOTE + Random Forest | 93.34% | 0.7005 | 0.8212 | 0.2971 | 0.4364 | 0.8142 | 0.5112 |
| **XGBoost** | **93.64%** | **0.7302** | 0.7956 | 0.3586 | **0.4943** | 0.8162 | **0.5287** |

---

## Repository Structure

```text
├── index.html                    # Interactive GitHub Pages portfolio site (Chart.js)
├── assets/
│   ├── css/styles.css            # Responsive portfolio styling
│   └── js/main.js                # Interactive chart configurations & tab logic
├── src/                          # Reconstructed reproducible Python pipeline (from IT 462 report spec)
│   ├── 01_data_cleaning.py       # HMDA extraction, domain screening & missingness audit
│   ├── 02_feature_engineering.py # DTI engineering, log(1+X), leakage audit, VIF, OHE & ranking
│   ├── 03_modeling_evaluation.py # 6 model benchmarks & HC3 logistic odds ratios
│   └── 04_subgroup_audit.py      # Adverse Impact Ratio (AIR) & demographic ablation check
├── requirements.txt
└── README.md
```

> **Note on `src/` scripts:** The Python modules in `src/` were reconstructed to faithfully implement the exact preprocessing rules, feature definitions, and model hyperparameters documented in the IT 462 report so the workflow can be reproduced against the public 2024 FFIEC HMDA Massachusetts CSV (`https://ffiec.cfpb.gov/data-publication/2024`).

---

## Quick Start

### 1. Host on GitHub Pages
1. Create a new GitHub repository (e.g., `mortgage-approval-classification`).
2. Push all files in this folder to `main`.
3. Go to **Repository Settings → Pages → Build and deployment → Deploy from a branch (`main` / `/ (root)`)**.
4. Your portfolio page will be live at `https://<your-username>.github.io/mortgage-approval-classification/`.

### 2. Run the Reconstructed Python Pipeline
```bash
pip install -r requirements.txt
# Place the 2024 FFIEC HMDA Massachusetts LAR CSV at data/2024_hmda_ma_raw.csv
python src/01_data_cleaning.py
python src/03_modeling_evaluation.py
python src/04_subgroup_audit.py
```

---

## Team & Attribution (IT 462 EDA — Group B14)

Carried out at **Dhirubhai Ambani University (DA-IICT)** under the guidance of **Dr. Gopinath Panda** (December 2026):

- **Prakriti Pandey (202401164, B.Tech ICT)** — Feature selection, VIF multicollinearity diagnostics, feature-importance ranking, final feature-matrix preparation, XGBoost implementation, class-imbalance experiments, model comparison, and subgroup approval audit.
- **Vignes Vinod (202403049, B.Tech MnC)** — Multivariate EDA, correlation analysis, categorical encoding, target-leakage screening, Logistic Regression & Random Forest modeling.
- **Patel Rashi Kamaleshkumar (202401154, B.Tech ICT)** — Missing-value & HMDA reporting-category analysis, median imputation & verification, property/outcome analysis, log transformations, DTI engineering.
- **Patel Vishwa Dilipbhai (202401451, B.Tech ICT)** — HMDA extraction & filtering, deduplication, domain & statistical outlier screening, univariate demographic/loan EDA, visualization.
