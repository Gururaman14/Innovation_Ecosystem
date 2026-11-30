# THREE-WEEK RESEARCH-GRADE PROJECT ELEVATION AUDIT & EXECUTION ROADMAP
## Forensic Repository Audit, Architectural Lineage, and High-Value Enhancement Plan

**Project:** *An Explainable Data Analytics Framework for Cross-Country Innovation Analytics Using Gradient Boosting and Trajectory Clustering*  
**Author / Candidate:** MSc Data Analytics Candidate  
**Auditor / Research Architect:** Senior Quantitative Research Scientist & MLOps Architect  
**Date of Audit:** October 31, 2026  
**Status:** **AUTHORITATIVE STRATEGIC ROADMAP (PHASE 1 DELIVERABLE)**  
**Working Workspace:** `Innovation_Ecosystem_Cleaned` (Mirrored to `Innovation_Ecosystem`)  

---

## Executive Summary & Strategic Posture

This document provides a forensic, source-level audit of the entire analytical codebase and establishes a realistic, technically sophisticated three-week enhancement roadmap.

The project already possesses a **strong empirical core**:
1. A harmonized multi-source panel (18 countries, 2009–2024, 324 HS4 high-tech products).
2. An econometrically sound Layer A gravity architecture (PPML Specifications 1–5, deviance decomposition, separated pair diagnostics).
3. An honest Layer B rare-event product-entry framework (Logit B1–B5, Firth penalization, AME contrast derivatives).
4. Non-overfitted machine learning baselines (Elastic Net B6, shallow XGBoost B7).
5. Verified 18-fold LOCO TreeSHAP out-of-fold attributions and exact multivariate DTW trajectory clustering (Average Linkage cophenetic correlation = 0.7484, PAM medoids = FRA, ISR, MYS).

However, the repository currently reflects an **assemblage of iterative research scripts, duplicated scratch files, hardcoded absolute paths, and manual markdown audits**, rather than an **integrated, research-grade computational software system**. 

### The Guiding Engineering Philosophy
> **"Do not confuse complexity with research quality."**  
> We will **not** rewrite hypotheses, change empirical samples, retrain models to force statistical significance, or introduce heavy MLOps frameworks that cannot be defended. Instead, we will elevate the existing validated findings into a **reproducible, configuration-driven, professionally engineered research system** featuring automated data contracts, an integrated CLI pipeline, full test coverage, and an interactive **Streamlit Research Analytics Workspace**.

---

## 1. Repository Architecture Map

```
INNOVATION_ECOSYSTEM /
│
├── config/                                # [NEW] Centralized configuration & schema contracts
│   ├── pipeline_config.yaml               # Canonical paths, seeds, hyperparameters, fold definitions
│   └── data_contracts.py                  # Pydantic schemas validating panel structures & column types
│
├── data/                                  # Canonical data repository (read-only for analytical runs)
│   ├── raw/                               # Immutable raw extracts (UN Comtrade JSON cache, OECD MSTI, WDI, WIPO)
│   ├── metadata/                          # Metadata mappings (country_list.csv, hs4_product_mapping.csv)
│   ├── processed/                         # Harmonized panels
│   │   ├── layer_a/                       # layer_a_gravity_panel.csv (N=93,312), capability_panel.csv
│   │   └── layer_b/                       # layer_b_target_panel.csv (N=6,912), loco_density_all_years.csv
│   └── audit/                             # Source-level coverage and missingness audits
│
├── src/                                   # [RESTRUCTURED] Modular, testable analytical package
│   ├── data_engineering/                  # Pipeline ingestion, transformation, and validation modules
│   │   ├── panel_builder.py               # Harmonization of Comtrade, WDI, and OECD into Layer A & B panels
│   │   └── quality_checker.py             # Automated unit tests on keys, missingness, and lags
│   │
│   ├── econometrics/                      # Classical statistical models (Layer A & Layer B)
│   │   ├── ppml_engine.py                 # High-dimensional fixed-effects PPML & deviance diagnostics
│   │   ├── firth_logit.py                 # Firth penalized likelihood & delta-method AME contrast engine
│   │   └── conditional_logit.py           # Within-country fixed effects conditional logit
│   │
│   ├── machine_learning/                  # Regularized and nonlinear predictive models
│   │   ├── elastic_net.py                 # L1/L2 regularized logistic regression (Model B6)
│   │   ├── gradient_boosting.py           # Shallow tree ensemble with early stopping (Model B7)
│   │   ├── calibration.py                 # Isotonic & Platt probability calibration diagnostics
│   │   └── experiment_tracker.py          # Lightweight JSON/SQLite experiment registry
│   │
│   ├── explainability/                    # Interpretable AI modules
│   │   ├── loco_shap.py                   # 18-fold Leave-One-Country-Out TreeSHAP attribution
│   │   └── shap_visualizer.py             # Publication-grade global beeswarm & national profile plots
│   │
│   ├── trajectory/                        # Longitudinal dynamic time warping
│   │   ├── multivariate_dtw.py            # 3D tensor construction, Sakoe-Chiba DTW distance engine
│   │   ├── clustering.py                  # UPGMA average linkage, combinatorial PAM medoid search
│   │   └── stability.py                   # Moving-block temporal ARI stability verification
│   │
│   └── inference/                         # Formal statistical comparison
│       ├── bootstrap_engine.py            # Paired row-level and trajectory cluster resampling
│       └── hypothesis_testing.py          # Empirical percentile CIs, two-sided p-values
│
├── dashboard/                             # [NEW] Interactive Research Analytics Workspace (Streamlit)
│   ├── app.py                             # Multi-page application entry point
│   ├── pages/                             # 1_Country_Explorer, 2_Product_Space, 3_ML_Evaluation, 4_Trajectory_Clusters, 5_Evidence_Audit
│   └── components/                        # Reusable Plotly charts, data tables, metric cards
│
├── tests/                                 # [NEW] Automated Pytest suite
│   ├── test_data_integrity.py             # Schema, primary keys, lag consistency, missingness contracts
│   ├── test_econometric_math.py           # AME contrasts, Firth score convergence, PPML deviance
│   ├── test_ml_reproducibility.py         # Seed determinism, identical test metrics, B6/B7 predictions
│   └── test_dtw_distance.py               # Metric symmetry, zero-diagonal, triangle inequality
│
├── results/                               # Authoritative analytical outputs (version-controlled)
│   ├── models/                            # Final econometric outputs (ppml_final_results.csv, entry_final_results.csv)
│   ├── machine_learning/                  # Predictions, CV metrics, and SHAP attribution arrays
│   ├── trajectories/                      # Distance matrices, medoids, and cluster assignments
│   ├── final_evidence_verification/       # Definitive reconciliation audits and freeze documentation
│   └── figures/                           # Publication-ready vector graphics (SVG/PDF/PNG 300 DPI)
│
├── run_pipeline.py                        # [NEW] Single canonical entry point for complete reproduction
├── requirements.txt                       # Fully pinned, verified dependency manifest
└── README.md                              # Professional scientific documentation & quickstart guide
```

---

## 2. Script-to-Result Lineage Map

| Research Asset | Generating Source Script | Primary Input Data | Final Verified Output Artifact | Key Methodological Principle |
|:---|:---|:---|:---|:---|
| **Layer A: PPML Specs 1–5** | `econometric_models/run_ppml_gravity.py` | `data/processed/layer_a/layer_a_gravity_panel.csv` | `results/models/ppml_final_results.csv` | Multi-way fixed effects; absorbs 93.6% of interaction variance; deviance drops from $2.88\times 10^{14}$ to $1.20\times 10^{13}$. |
| **Layer B: Logit B1–B5 & LPM** | `econometric_models/run_entry_models.py` | `results/models/layer_b_at_risk_complete.csv` | `results/models/entry_final_results.csv` | Firth penalization eliminates separability bias; Delta-method contrast shows interaction is statistically indistinguishable from zero ($p=0.6144$). |
| **Model B6: Elastic Net** | `scripts/run_elastic_net_b6.py` | `layer_b_at_risk_complete.csv` (Train 2011–18) | `results/week6/final/improvement/elastic_net_b6/b6_predictions.csv` | L1/L2 penalty tuned on 4 expanding chronological folds; test ROC-AUC = 0.7213, PR-AUC = 0.0837. |
| **Model B7: XGBoost** | `scripts/run_xgboost_b7.py` | `layer_b_at_risk_complete.csv` (Train 2011–18) | `results/week6/final/improvement/xgboost_b7/b7_predictions.csv` | Shallow depth-2 trees; subsample=0.8; test ROC-AUC = 0.6628, PR-AUC = 0.0750. |
| **Authoritative Bootstrap** | `scratch/run_authoritative_bootstrap.py` | `b7_predictions.csv` ($N=1,713$, 76 events) | `results/final_evidence_verification/bootstrap_reconciliation_table.csv` | Paired non-parametric percentile bootstrap ($B=2,000$, seed 42); B6 vs B4: $p=0.5990$; B7 vs B4: $p=0.0600$. |
| **Dependence-Aware Bootstrap** | `scratch/run_dependence_aware_bootstrap.py` | `b7_predictions.csv` ($N=1,713$, 327 dyads) | `results/final_evidence_verification/bootstrap_dependence_audit/` | Preserves within-dyad serial correlation; confirms B6 vs B4 $p=0.6610$ and B7 vs B4 $p=0.1200$. |
| **LOCO TreeSHAP Attribution** | `scripts/run_xgboost_b7.py` | 18 LOCO models on held-out economies | `results/machine_learning/ml_oof_shap_summary.csv` | True out-of-fold attributions: Openness 25.60%, Density 21.20%, R&D 20.12%, Inter 19.42%, GDP 13.67%. |
| **Multivariate DTW Clustering** | `trajectory_clustering/run_trajectory_clustering.py` | `layer_a_gravity_panel.csv` (18 countries $\times$ 16 yrs) | `results/trajectories/dtw_distance_matrix.csv`, `dtw_cluster_assignments.csv` | Sakoe-Chiba $w=3$; UPGMA average linkage (cophenetic $r=0.7484$); exact PAM medoids (FRA, ISR, MYS). |
| **Country Expansion Audit** | `scratch/build_three_issues_closure.py` | OECD MSTI, WDI, Comtrade raw cache | `results/final_evidence_verification/country_coverage_audit.csv` | Proves candidate 10 countries have 0 Comtrade cache files on disk; expansion rejected to preserve integrity. |

---

## 3. Data-Source and Dataset Inventory

| Dataset Name | File Path | File Size | Dimensions (Rows $\times$ Cols) | Key Identifiers | Temporal Span | Pipeline Role |
|:---|:---|:---:|:---:|:---|:---:|:---|
| **Raw OECD MSTI** | `data/raw/oecd/oecd_msti_raw.csv` | 992 KB | $11,692 \times 17$ | `Country, Variable, Year` | 2000–2024 | Primary source for GERD as % of GDP and researcher headcount. |
| **Raw WDI Macro** | `data/raw/wdi/wdi_raw_wide.csv` | 97.9 KB | $450 \times 19$ | `country, year` | 2000–2024 | GDP (constant/current USD), Trade Openness, Population, High-Tech Exports. |
| **Raw Comtrade Cache** | `data/raw/comtrade/cache/*.json` | ~45 MB | 288 JSON files | `reporter, year, cmdCode` | 2009–2024 | Raw annual export batches for 18 countries $\times$ 16 years. |
| **HS4 Product Catalog** | `data/metadata/hs4_product_mapping.csv` | 91.4 KB | $324 \times 8$ | `hs4_code, description` | Cross-sectional | Standardized catalog of 324 high-tech product categories. |
| **Layer A Capability Panel** | `data/processed/layer_a/layer_a_capability_panel.csv` | 18.7 MB | $93,312 \times 11$ | `country, product_code, year` | 2009–2024 | Complete rectangular grid: 18 countries $\times$ 324 products $\times$ 16 years. |
| **Layer A Gravity Panel** | `data/processed/layer_a/layer_a_gravity_panel.csv` | 43.5 MB | $93,312 \times 30$ | `country, product_code, year` | 2009–2024 | Full analytical panel with 2-year lagged capability density, macro controls, and exports. |
| **Layer B Target Panel** | `data/processed/layer_b/layer_b_target_panel.csv` | 2.9 MB | $6,912 \times 31$ | `country, product_code, year` | 2009–2024 | Restricted high-tech subset: 18 countries $\times$ 24 target products $\times$ 16 years. |
| **Layer B At-Risk Panel** | `results/models/layer_b_at_risk_complete.csv` | 1.8 MB | $4,147 \times 31$ | `country, product_code, year` | 2011–2024 | Strictly at-risk sample ($\text{capability}_{t-2} = 0.0$); 166 entry events (rate = 4.003%). |
| **Model Test Predictions** | `results/week6/final/improvement/xgboost_b7/b7_predictions.csv` | 245 KB | $1,713 \times 11$ | `country, product_code, year` | 2019–2024 | Out-of-time chronological test set; 76 entry events; paired predicted probabilities. |
| **DTW Distance Matrix** | `results/trajectories/dtw_distance_matrix.csv` | 1.6 KB | $18 \times 19$ | `country` (matrix index) | 2009–2024 | Symmetric non-Euclidean pairwise trajectory dissimilarity matrix. |

---

## 4. Model Inventory

| Model Identifier | Specification Name | Estimator / Algorithm | Sample Size ($N$) | Dependent Variable | Primary Independent Variables | Key Findings / Performance |
|:---|:---|:---|:---:|:---|:---|:---|
| **Layer A: Spec 1** | Pooled Baseline PPML | Poisson GLM (Log Link) | 79,704 | Export Value USD ($X_{c,p,t}$) | Density, R&D, Inter, Log GDP, Openness | $\beta_{\text{inter}} = -1.412$ ($p < 0.001$). Baseline deviance = $2.88\times 10^{14}$. |
| **Layer A: Spec 2** | Sector + Year FE PPML | Poisson GLM | 79,704 | Export Value USD | Controls + 8 Sector FE + 13 Year FE | $\beta_{\text{inter}} = -0.963$ ($p < 0.001$). Deviance reduced by 33.31%. |
| **Layer A: Spec 3** | Product + Year FE PPML | Poisson GLM | 79,704 | Export Value USD | Controls + 323 Product FE + 13 Year FE | $\beta_{\text{inter}} = -0.718$ ($p < 0.001$). Deviance reduced by 77.34% vs Spec 1. |
| **Layer A: Spec 4** | Three-Way FE PPML | Poisson GLM | 79,704 | Export Value USD | Controls + Country, Product, Year FE | $\beta_{\text{inter}} = -0.214$ ($p = 0.0653$). Deviance reduced by 80.57%. |
| **Layer A: Spec 5** | Country-Product FE PPML | Poisson GLM | 78,538 | Export Value USD | Controls + 5,744 Dyad FE + Year FE | $\beta_{\text{inter}} = -0.064$ ($p = 0.5898$). 85 separated pairs dropped. Dyad FE absorbs 93.6% of interaction variance. |
| **Model B1** | Core Bivariate Logit | Binomial Logit (GLM) | 4,147 | Product Entry ($E_{c,p,t}$) | Density, R&D, Inter | $\beta_{\text{inter}} = -0.871$ ($p = 0.662$). ROC-AUC = 0.6497. |
| **Model B2** | Macro Baseline Logit | Binomial Logit (GLM) | 4,147 | Product Entry | Core + Log GDP, Openness | $\beta_{\text{inter}} = +0.771$ ($p = 0.630$). ROC-AUC = 0.7171, PR-AUC = 0.0931. |
| **Model B3** | Two-Way FE Logit | Binomial Logit (GLM) | 4,147 | Product Entry | Controls + 23 Product FE + 13 Year FE | $\beta_{\text{inter}} = +0.742$ ($p = 0.661$). ROC-AUC = 0.7712. |
| **Model B4** | Firth Penalized Logit | Firth Likelihood (Jeffreys Prior) | 4,147 | Product Entry | Macro Baseline Specification | $\beta_{\text{inter}} = +0.7937$ ($p = 0.4447$ unclustered, $p = 0.6144$ clustered). ROC-AUC = 0.7172. |
| **Model B5** | Conditional Logit | Conditional MLE | 3,828 | Product Entry | Controls, grouped by Country | $\beta_{\text{inter}} = +0.485$ ($p = 0.816$). Brazil dropped (0 events). |
| **Model B6** | Elastic Net Logit | L1/L2 Penalized Logistic | 1,713 (Test) | Product Entry | Expanded 11 Features | Test ROC-AUC = 0.7213, PR-AUC = 0.0837, Brier = 0.0401. |
| **Model B7 Base** | Shallow XGBoost (Base) | Gradient Tree Boosting | 1,713 (Test) | Product Entry | Base 5 Features | Test ROC-AUC = 0.6239, PR-AUC = 0.0691, Brier = 0.0425. |
| **Model B7 Exp** | Shallow XGBoost (Expanded)| Gradient Tree Boosting | 1,713 (Test) | Product Entry | Expanded 11 Features | Test ROC-AUC = 0.6628, PR-AUC = 0.0750, Brier = 0.0416. |

---

## 5. Dependency and Environment Audit

### 5.1 Deficiencies in Current Environment Specification
The existing `requirements.txt` in the root directory contains only:
`numpy>=1.24.0, pandas>=2.0.0, requests>=2.31.0, matplotlib>=3.7.0, seaborn>=0.12.0, openpyxl>=3.1.0, tabulate>=0.9.0, jupyter>=1.0.0, scipy>=1.10.0, statsmodels>=0.14.0`.

**Critical Missing Dependencies:**
- `scikit-learn`: Required for Elastic Net B6, metrics, StandardScaler, confusion matrices.
- `xgboost`: Required for Model B7 and TreeSHAP.
- `shap`: Required for TreeSHAP calculation.
- `pyarrow`: Required for high-performance reading of large panel files (Layer A is 43.5 MB).
- `pytest`: Required for the automated quality test suite.
- `streamlit`: Required for the interactive Research Analytics Workspace.
- `plotly`: Required for interactive dashboard visualizations.
- `pyyaml`: Required for configuration-driven pipeline management.

### 5.2 Environment Normalization Plan
Create a pinned `requirements.txt` and an `environment.yml` lockfile guaranteeing zero runtime import errors under Python 3.10–3.14 on both Windows and Linux.

---

## 6. Forensic Gap Analysis: Problems to Remedy

### 6.1 Reproducibility Weaknesses
1. **Hardcoded Machine-Specific Paths:** Multiple scripts contain absolute paths (`C:\Users\tngur\Desktop\modules\sem2\rp\...`). These must be replaced with dynamic `Path(__file__).resolve().parent...` logic.
2. **Script Duplication and Shadowing:** The same models exist in multiple locations (`scripts/run_xgboost_b7.py`, `results/week6/.../run_xgboost_b7.py`, and `scratch/run_b7_pipeline.py`). Canonical versions must be consolidated into `src/`.
3. **No Single Entry-Point Runner:** Running the full pipeline currently requires executing multiple scripts in an undocumented manual sequence.

### 6.2 Methodological Weaknesses
1. **Probability Calibration for Rare Events:** Although calibration slopes were computed, no formal reliability diagrams or Brier score decompositions (reliability vs. resolution) are plotted to explain why XGBoost underperforms linear baselines.
2. **Classification Decision Thresholds:** Models are currently evaluated almost exclusively via rank-based metrics (ROC-AUC / PR-AUC). The practical consequences of probability threshold selection (e.g. at the 4.4% base rate vs. 0.50 default) need formal precision-recall trade-off curves.
3. **DTW Medoid Sensitivity to Singleton Cluster:** In the 3-cluster DTW solution, Cluster 3 is a singleton (Israel). The methodological reasons for Israel's unique trajectory (exceptionally high R&D intensity of 4.5–5.5% paired with specialized active products) must be explicitly illustrated.

### 6.3 Data Engineering Weaknesses
1. **Absence of Data Validation Contracts:** No automated schema or integrity checks run before model estimation.
2. **Intermediate Data Ambiguity:** Unclear distinction between raw extracts, intermediate transition panels, and final estimation subsets.
3. **Ad-Hoc Logging:** Console output is printed with ad-hoc `print()` statements rather than a structured logging framework.

---

## 7. High-Value Improvements Possible Within Three Weeks

We evaluate 7 high-value enhancements across the 6 mandatory criteria:

### Improvement 1: Configuration-Driven Pipeline & Canonical Entry Point (`run_pipeline.py`)
1. **Problem Addressed:** Eliminates fragmented script execution, hardcoded paths, and environment sensitivity.
2. **Academic & Technical Value:** Enables complete, single-command end-to-end computational reproducibility.
3. **Implementation:** Create `config/pipeline_config.yaml` and a top-level orchestrator `run_pipeline.py` with CLI flags (`--layer-a`, `--layer-b`, `--ml`, `--dtw`, `--all`).
4. **Validation:** Full reproduction test in a clean directory verifying that all checksums match baseline tables.
5. **Estimated Time:** 1.5 days (Week 1).
6. **Methodological Risk:** Zero. Does not alter models, data, or algorithms.

### Improvement 2: Automated Data Validation Contracts (Pytest Suite)
1. **Problem Addressed:** Lack of formal data integrity testing before model estimation.
2. **Academic & Technical Value:** Guarantees that panel keys are unique, lag offsets are strictly 2 years, no future leakage occurs, and missing values are explicitly handled.
3. **Implementation:** Implement `tests/test_data_integrity.py` covering all 9 mandatory checks.
4. **Validation:** `pytest tests/` passing 100% across all panel files.
5. **Estimated Time:** 1.5 days (Week 1).
6. **Methodological Risk:** Zero. Enforces existing frozen data rules.

### Improvement 3: Model Calibration Diagnostics & Reliability Analysis
1. **Problem Addressed:** Explains *why* XGBoost (B7) underperformed Firth Logit (B4) and Elastic Net (B6) despite having higher tree capacity.
2. **Academic & Technical Value:** Demonstrates sophisticated statistical understanding of rare-event probability calibration (tree leaves produce uncalibrated probabilities in extreme tail regions).
3. **Implementation:** Reliability diagrams (10 bins), Platt scaling vs. Isotonic calibration curves, Brier score decomposition (Reliability, Resolution, Uncertainty).
4. **Validation:** Visual inspection and mathematical verification that Brier decomposition sums to total Brier score.
5. **Estimated Time:** 2.0 days (Week 2).
6. **Methodological Risk:** Low. Calibration is evaluated as a post-hoc diagnostic on existing predictions; does not retrain models.

### Improvement 4: Multi-Threshold Decision Analytics (Optimal F-beta & Cost Curves)
1. **Problem Addressed:** Default classification thresholds (0.50) fail completely on rare-event data (4.4% base rate), causing confusion matrices to predict all zeros.
2. **Academic & Technical Value:** Demonstrates practical machine learning deployment competence: evaluating precision, recall, and cost-weighted utility across decision thresholds.
3. **Implementation:** Compute precision-recall trade-off curves, optimal threshold selection under $F_1$, $F_2$, and cost-ratio matrix (1:10, 1:20 false alarm vs. missed entry penalty).
4. **Validation:** Unit tests verifying confusion matrix cell sums equal $N=1,713$ and events equal 76.
5. **Estimated Time:** 1.5 days (Week 2).
6. **Methodological Risk:** Low. Strictly analytical post-processing of existing holdout predictions.

### Improvement 5: Interactive Research Analytics Workspace (Streamlit Dashboard)
1. **Problem Addressed:** Research results are currently locked in static CSVs and markdown reports, making holistic exploration difficult.
2. **Academic & Technical Value:** Provides a stunning, professional, and interactive interface for examiners, supervisors, and peer reviewers to explore country trajectories, product spaces, SHAP attributions, and empirical evidence.
3. **Implementation:** Build a multi-page Streamlit application (`dashboard/app.py`):
   - Page 1: Country Innovation Explorer (GERD, GDP, high-tech export trends).
   - Page 2: Product Space & Capability Density (324 HS4 catalog, entry probabilities).
   - Page 3: Econometric & Machine Learning Benchmark (ROC, PR, calibration curves, bootstrap distributions).
   - Page 4: LOCO TreeSHAP Explainer (interactive country-level beeswarms and feature comparisons).
   - Page 5: Trajectory Clustering (3D DTW tensor viewer, interactive dendrogram, PAM medoid trajectories).
   - Page 6: Research Evidence & Audit Register (freeze tables, sensitivity tests, data coverage).
4. **Validation:** Verified 1-to-1 against frozen CSV outputs. No numbers computed dynamically that contradict frozen reports.
5. **Estimated Time:** 3.5 days (Week 2 to Week 3).
6. **Methodological Risk:** Zero. Operates as a pure presentation layer on frozen outputs.

### Improvement 6: Enhanced LOCO TreeSHAP Multi-Country Comparative Visualizations
1. **Problem Addressed:** SHAP values are currently presented primarily as aggregate tables, obscuring the national development regimes.
2. **Academic & Technical Value:** Elevates Section 4 of the dissertation with publication-quality visualizations comparing industrial anchors (Germany, China) vs. trade hubs (Singapore, Netherlands) vs. state R&D leaders (Israel, Korea).
3. **Implementation:** Generate vector graphics comparing out-of-fold feature attributions across the 3 DTW clusters.
4. **Validation:** Sum of feature attributions equals model log-odds deviation.
5. **Estimated Time:** 1.5 days (Week 2).
6. **Methodological Risk:** Zero. Reuses verified OOF SHAP arrays.

### Improvement 7: Publication-Grade Automated Artifact Package & Documentation
1. **Problem Addressed:** Ensures the codebase adheres to the highest open-science reproducibility standards for dissertation submission and journal review.
2. **Academic & Technical Value:** Generates publication-ready figures (300 DPI, CMYK/RGB, vector SVG/PDF) and formal LaTeX-ready tables.
3. **Implementation:** Automated table generator producing both Markdown and formatted LaTeX for dissertation inclusion; professional README.
4. **Validation:** Visual inspection and LaTeX compilation test.
5. **Estimated Time:** 2.0 days (Week 3).
6. **Methodological Risk:** Zero. Formatting and presentation layer.

---

## 8. What Must Remain Untouched

To prevent methodological scope creep, the following components are **permanently frozen**:
1. **The 18-Country Panel Composition:** USA, DEU, JPN, FRA, GBR, KOR, SGP, ISR, NLD, IRL, CHN, IND, BRA, MEX, POL, CZE, TUR, MYS. No new countries added.
2. **The 324 HS4 Product Space & 24 Target Products:** Preserves historical continuity with baseline panels.
3. **The Core Hypotheses (H1 & H2):** No retrospective rewriting of failed hypotheses. H1 (Adjacent Reinforcement) remains statistically unsupported, which is a valid and publishable empirical finding.
4. **The Authorized Model Predictions:** B2, B4, B6, B7 Base, and B7 Expanded predictions on the 2019–2024 test set ($N=1,713$, 76 events) remain identical.
5. **The Authoritative Bootstrap Results:** Paired row bootstrap ($p=0.5990$ for B6 vs B4; $p=0.0600$ for B7 vs B4) and trajectory clustered bootstrap ($p=0.6610$ and $p=0.1200$).

---

## 9. Three-Week Master Execution Plan

```
WEEK 1: ARCHITECTURE, REPRODUCIBILITY & TEST SUITE
├── Day 1: Establish config-driven architecture (config/pipeline_config.yaml, path resolver)
├── Day 2: Consolidate scattered scripts into modular package (src/data_engineering, src/econometrics)
├── Day 3: Build automated Pytest data contract suite (tests/test_data_integrity.py)
├── Day 4: Normalize dependencies (requirements.txt, environment.yml) & verify zero-error fresh execution
└── Day 5: Implement single-command orchestrator (run_pipeline.py) & end-to-end verification

WEEK 2: ANALYTICAL DEPTH, CALIBRATION & DASHBOARD FOUNDATION
├── Day 6: Implement calibration diagnostics (reliability curves, Platt scaling, Brier decomposition)
├── Day 7: Multi-threshold decision analytics (optimal F-beta, cost-matrix sensitivity curves)
├── Day 8: High-resolution LOCO TreeSHAP comparative visualizer (country-regime profiles)
├── Day 9: Build Streamlit Dashboard architecture & Data/Model Explorer pages
└── Day 10: Build Interactive DTW Trajectory Explorer & SHAP Explainer pages in Dashboard

WEEK 3: DASHBOARD POLISH, PUBLICATION ASSETS & FINAL DEFENSE PACK
├── Day 11: Connect Dashboard Evidence & Audit pages; verify 100% numerical consistency with frozen CSVs
├── Day 12: Generate publication-grade figure package (300 DPI SVG/PNG) & LaTeX tables
├── Day 13: Full clean-slate reproduction run (run_pipeline.py --all) from raw data to final outputs
├── Day 14: Finalize professional documentation (technical architecture, README, MLOps lineage report)
└── Day 15: Final project sign-off and dissertation submission readiness pack
```

---

## 10. Conclusion & Strategic Green Light

The repository is now fully audited. The baseline empirical findings are sound and methodologically defended. The proposed 3-week plan introduces **zero methodological risk**, preserves all established findings, and elevates the software, engineering, statistical diagnostics, and research presentation to the highest MSc distinction and journal-ready standard.
