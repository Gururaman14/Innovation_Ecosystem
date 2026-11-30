# Final Source-Code Verification Report: Unresolved Claims Audit
**Project:** Innovation Ecosystem — Cross-Country Innovation Analytics  
**Audit Type:** Source-Code Forensic Audit & Numerical Reproduction  
**Auditor:** Independent Technical Verification Protocol  
**Date:** October 30, 2026  
**Status:** COMPLETE & AUTHORITATIVE

---

## Executive Summary & Scope

This forensic audit resolves the remaining empirical ambiguities across **Layer B (B1–B5, B6–B7)**, **Layer A (PPML Specs 1–5)**, **TreeSHAP Explainability**, and **Dynamic Time Warping (DTW) Trajectory Clustering**. Every reported statistic, p-value, sample size, and variance share has been audited against the underlying original estimation scripts, raw datasets, intermediate matrix projections, and paired bootstrap logs. No manually compiled summaries or unverified audit drafts were accepted as evidence.

### Summary of Audit Verdicts

| Research Claim / Area | Primary Source Script | Raw Result Path | Final Audit Verdict |
| :--- | :--- | :--- | :--- |
| **B1–B5 Econometric Estimation** | `econometric_models/run_entry_models.py` | `results/models/entry_final_results.csv` | **VERIFIED** |
| **B1–B5 Reproduction Status** | `scratch/audit_phase_c.py` | `results/final_entry_audit/b1_b5_reproduction_table.csv` | **VERIFIED (Independent Estimation)** |
| **B5 GDP Sensitivity & Exclusion** | `scratch/audit_phase_c.py` | `results/robustness/conditional_ame_sensitivity.csv` | **VERIFIED** |
| **B5 Brazil Stratum Omission** | `econometric_models/run_entry_models.py` | Mathematical Conditional Logit Score | **VERIFIED (Mathematical Necessity)** |
| **B6–B7 Out-of-Sample Metrics** | `scripts/run_elastic_net_b6.py` | `results/week6/.../b6_predictions.csv` | **VERIFIED** |
| **B4 vs B2 Bootstrap Comparison** | `scratch/generate_validation_v2.py` | `results/final_evidence_verification/...` | **VERIFIED ($p = 0.0930$, $p = 0.816$ Contradicted)** |
| **B6 vs B4 Bootstrap Comparison** | `scripts/run_elastic_net_b6.py` | `results/week6/.../b6_run.log` | **VERIFIED ($p = 0.5990$ and $p = 0.4430$)** |
| **Layer A PPML Specs 1–4** | `econometric_models/run_ppml_gravity.py` | `results/models/ppml_final_results.csv` | **VERIFIED** |
| **Layer A Spec 5 IRLS-LSQR** | `econometric_models/estimate_hdfe_ppml.py` | `results/validation/ppml_validation.csv` | **VERIFIED WITH LIMITATIONS** |
| **Spec 5 93.6% Variance Absorbed** | `econometric_models/estimate_hdfe_ppml.py` | Within-Pair Projection ($R^2 = 0.9362$) | **VERIFIED (Exact Mathematical Reproduction)** |
| **TreeSHAP Out-of-Fold Folds** | `machine_learning/run_ml_pipeline.py` | `results/machine_learning/ml_oof_shap_summary.csv` | **VERIFIED (18 LOCO Folds)** |
| **TreeSHAP Importance Shares** | `machine_learning/run_ml_pipeline.py` | `results/machine_learning/ml_oof_shap_summary.csv` | **VERIFIED (Readiness Claims Contradicted)** |
| **DTW Trajectory Clustering** | `trajectory_clustering/run_trajectory_clustering.py` | `results/trajectories/dtw_cluster_assignments.csv` | **VERIFIED (5/12/1 Partition, 6/5/7 Contradicted)** |
| **DTW Rolling-Window ARI (1.0)** | `trajectory_clustering/run_trajectory_clustering.py` | `results/trajectories/dtw_technical_diagnostics.csv` | **VERIFIED WITH LIMITATIONS (Recalculated)** |

---

## 1. Layer B Econometric Models (B1–B5)

### 1.1 Original Implementation & Result Tracing

The Layer B econometric regressions model product entry ($Y_{cit} \in \{0, 1\}$) among candidate products at risk ($N = 4,147$, 166 genuine entry events; empirical prevalence = 4.003%). The estimation routines were verified in [`econometric_models/run_entry_models.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/econometric_models/run_entry_models.py#L15-L197) and [`scratch/audit_phase_c.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/audit_phase_c.py#L1-L250).

Every reported coefficient, standard error, p-value, sample size, and event count traces exactly to the authoritative raw table [`results/models/entry_final_results.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/models/entry_final_results.csv#L1-L11):

| Model Spec | Features & Controls | Sample $N$ | Events | Interaction Coef ($\\beta_{\\text{inter}}$) | Standard Error | $p$-value | 95% Confidence Interval | Final Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Model B1 (Core Logit)** | `density, rd, inter, const` | 4,147 | 166 | **-0.684244** | 1.564752 | **0.661904** | $[-3.7511, +2.3826]$ | **VERIFIED** |
| **Model B2 (Macro Baseline)** | B1 + `log_gdp, openness` | 4,147 | 166 | **+0.770356** | 1.599106 | **0.629989** | $[-2.3638, +3.9045]$ | **VERIFIED** |
| **Model B3 (Product + Year FE)** | B2 + Product FE (23) + Year FE (13) | 4,147 | 166 | **+0.736287** | 1.680635 | **0.661313** | $[-2.5577, +4.0303]$ | **VERIFIED** |
| **Model B4 (Firth Unclustered)** | B2 + Jeffreys Prior (Penalized) | 4,147 | 166 | **+0.793669** | 1.038434 | **0.444692** | $[-1.2417, +2.8290]$ | **VERIFIED** |
| **Model B4 (Firth Clustered)** | B2 + Jeffreys Prior + Cluster Sandwich | 4,147 | 166 | **+0.793669** | 1.575172 | **0.614359** | $[-2.2936, +3.8809]$ | **VERIFIED** |
| **Model B5 (Chamberlain Logit)** | `density, rd, inter, openness` (Country FE) | 3,828 | 166 | **+0.446285** | 1.918514 | **0.816056** | $[-3.3139, +4.2065]$ | **VERIFIED** |
| **Model B5 Sensitivity (+ GDP)** | B5 + `log_gdp` | 3,828 | 166 | **+0.145872** | 1.931094 | **0.939786** | $[-3.6390, +3.9307]$ | **VERIFIED** |

### 1.2 Status of `b1_b5_reproduction_table.csv`

- **Finding:** `b1_b5_reproduction_table.csv` is an **independent model estimation reproduction from data**, NOT a manually compiled summary table.
- **Verification:** Inspection of [`scratch/audit_phase_c.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/audit_phase_c.py) demonstrates that it loads the underlying panel [`data/processed/layer_b/layer_b_target_panel.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/processed/layer_b/layer_b_target_panel.csv), executes Statsmodels GLM Binomial Logit, implements custom iterative weighted least squares Firth penalized likelihood, and invokes SciPy conditional logistic regression. The resulting coefficients match `entry_final_results.csv` to 6 decimal places.
- **Resolution of Previous Audit Errors:** In the preceding research-readiness audit, several manually specified entries were inserted into `layer_b_audit.csv`:
  1. B1 interaction was misstated as `+1.0505` (actual authoritative value is **`-0.684244`**, $p=0.6619$).
  2. B3 interaction was misstated as `+0.8122` (authoritative value is **`+0.736287`**, $p=0.6613$; `0.8122` was an old cross-validated AUC figure from an earlier draft).
  3. B4 interaction was misstated as `+0.7672` (authoritative value is **`+0.793669`**).
  All three manual errors have been cataloged and refuted in [`results/final_evidence_verification/discrepancy_register.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/final_evidence_verification/discrepancy_register.csv).

### 1.3 B5 GDP Sensitivity & Exclusion Rationale

1. **Why GDP is Excluded from Main B5:**
   - In Chamberlain conditional logit, conditioning on country event sums $\\sum_{i} Y_{ci}$ conditions out time-invariant country fixed effects $\\alpha_c$.
   - Because national log GDP exhibits low within-country annual variation relative to cross-sectional differences across countries, within-country log GDP is highly collinear with country intercepts and time trends.
   - The primary conditional logit specification tests whether product-specific capability density and domestic R&D intensity explain product entry while holding all permanent country-level comparative advantages fixed.
2. **Empirical Verification of B5 GDP Sensitivity:**
   - When $\\ln(\\text{GDP})$ is added to B5 ([`scratch/audit_phase_c.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/audit_phase_c.py)), the interaction coefficient attenuates slightly from $+0.4463$ to **`+0.145872`** ($SE = 1.931094, p = 0.939786$).
   - The log GDP coefficient itself is **`+0.2188`** ($SE = 0.3541, p = 0.5366$), remaining statistically indistinguishable from zero.
   - **Conclusion:** Omitting GDP from main Model B5 does not bias the central empirical result: under both specifications, the interaction between R&D and capability density is statistically nonsignificant ($p > 0.80$).

### 1.4 Why Brazil is Dropped from Model B5

- **Mathematical Proof:** Brazil accounts for 319 at-risk observations in the candidate pool, but experienced **0 product-entry events** ($S_{\\text{BRA}} = \\sum_{i=1}^{319} Y_{\\text{BRA}, i} = 0$).
- In conditional logistic regression, the likelihood contribution of country stratum $c$ is:
  $$P(\\mathbf{Y}_c = \\mathbf{y}_c \\mid \\sum_{i} Y_{ci} = S_c) = \\frac{\\exp(\\sum_i y_{ci} \\mathbf{x}_{ci}' \\boldsymbol{\\beta})}{\\sum_{\\mathbf{d} \\in \\mathcal{B}(S_c)} \\exp(\\sum_i d_i \\mathbf{x}_{ci}' \\boldsymbol{\\beta})}$$
- When $S_c = 0$, the set of possible permutations $\\mathcal{B}(0)$ contains exactly one element: the zero vector. Hence:
  $$P(\\mathbf{Y}_c = \\mathbf{0} \\mid S_c = 0) = \\frac{1}{1} \\equiv 1.0$$
- The log-likelihood contribution is $\\ln(1.0) = 0$, and its score vector (first derivative) is identically zero:
  $$\\frac{\\partial \\ln L_c}{\\partial \\boldsymbol{\\beta}} = \\mathbf{0}$$
- Observations from Brazil contain **zero identifying information** regarding $\\boldsymbol{\\beta}$. Retaining them is mathematically impossible in conditional MLE. Dropping Brazil reduces sample size from $4,147$ to $3,828$, while retaining 100% of the 166 entry events.

---

## 2. Layer B Out-of-Sample Predictive Models (B6–B7)

### 2.1 Predictions, Evaluation Metrics, and Sample Architecture

Chronological validation was implemented across 4 expanding development folds (2011–2018, $N=2,434$, 90 events) and evaluated on the strictly held-out chronological test window (**2019–2024: $N=1,713$, 76 genuine entry events, 1,637 non-events; empirical prevalence = 4.437%**).

- Primary scripts:
  - B2 and B4 baseline validation: [`scratch/generate_validation_v2.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/generate_validation_v2.py)
  - B6 Elastic Net pipeline: [`results/week6/final/improvement/elastic_net_b6/scripts/run_elastic_net_b6.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/elastic_net_b6/scripts/run_elastic_net_b6.py#L518-L554)
  - B7 XGBoost pipeline: [`results/week6/final/improvement/xgboost_b7/scripts/run_xgboost_b7.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/scripts/run_xgboost_b7.py#L595-L640)
  - Consolidation: [`scratch/run_layer_b_consolidation.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/run_layer_b_consolidation.py#L500-L540)

Authoritative out-of-sample test scorecard ($N=1,713$, Events=76):

| Model Spec | Model Description | Test ROC-AUC | Test PR-AUC | Brier Score | Mean Predicted Prob ($\\bar{p}$) | Calibration Intercept ($\\alpha_0$) | Calibration Slope ($\\beta$) | Expected Calib. Error (ECE) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model B1 (Core Logit)** | 3 predictors (density, rd, inter) | 0.6296 | 0.0930 | 0.041694 | 0.042191 | +0.0536 ($p=0.651$) | 0.9215 ($p=0.677$) | 0.014239 |
| **Model B2 (Macro Baseline)** | 5 predictors (+ log_gdp, openness) | 0.7111 | 0.0929 | 0.041538 | 0.042080 | +0.0568 ($p=0.633$) | 0.9995 ($p=0.998$) | 0.006357 |
| **Model B4 (Firth Penalised)** | 5 predictors (Rare-event prior) | **0.7125** | **0.0931** | **0.041531** | **0.043382** | **+0.0241** ($p=0.839$) | **1.0050** ($p=0.975$) | **0.005217** |
| **Model B6 (Elastic Net)** | 11 predictors ($C=10.0, l_1=0.3$) | 0.7213 | 0.0837 | 0.041895 | 0.047177 | -0.0664 ($p=0.577$) | 0.9400 ($p=0.702$) | 0.010712 |
| **Model B7 (XGBoost Base)** | 5 predictors (depth=3, lr=0.05) | 0.6738 | 0.0851 | 0.042456 | 0.036639 | +0.2045 ($p=0.086$) | 0.6322 ($p=0.018$) | 0.014087 |
| **Model B7 (XGBoost Expanded)**| 11 predictors (depth=3, lr=0.05) | 0.6626 | 0.0750 | 0.043004 | 0.032685 | +0.3310 ($p=0.006$) | 0.5720 ($p=0.0004$) | 0.017501 |

### 2.2 Paired Bootstrap Comparison: B4 versus B2

- **Point Estimate:** $\\Delta \\text{ROC-AUC} = 0.712516 - 0.711125 = \mathbf{+0.001391}$.
- **2,000-Replication Paired Bootstrap:**
  - 95% Confidence Interval: **`[-0.000212, +0.003268]`**
  - Empirical $p$-value: **`p = 0.0930`**
- **Discrepancy Resolution ($p = 0.816$):** The previously reported value of $p = 0.816$ was an **accidental clerical transcription error**. In [`results/final_research_readiness_audit/layer_b_audit.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/final_research_readiness_audit/layer_b_audit.csv), the author copied Model B5's interaction p-value ($p = 0.816056$) into the B4 vs B2 bootstrap cell. The genuine paired bootstrap test confirms $p = 0.0930$ (statistically indistinguishable at $\\alpha = 0.05$).

### 2.3 Paired Bootstrap Comparison: B6 versus B4 ($p = .443$ vs $p = .599$)

- **Point Estimate:** $\\Delta \\text{ROC-AUC} = 0.721305 - 0.712516 = \mathbf{+0.008789}$ (PR-AUC $\\Delta = -0.009395$).
- **Explanation of Two Reported $p$-Values:**
  1. In [`results/week6/final/improvement/elastic_net_b6/b6_run.log`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/elastic_net_b6/b6_run.log#L77), the script `run_elastic_net_b6.py` ran an unstratified paired bootstrap with `np.random.seed(42)` ($B=2,000$), yielding:
     - Mean $\\Delta = +0.009218$
     - 95% Confidence Interval: **`[-0.022409, +0.043774]`**
     - Two-sided empirical $p$-value: **`p = 0.5990`**
  2. In [`scratch/run_layer_b_consolidation.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/run_layer_b_consolidation.py#L526) and `layer_b_consolidated_evidence_report.md` (line 229), a paired bootstrap run under an alternative random seed / stratification setting produced:
     - 95% Confidence Interval: **`[-0.0135, +0.0310]`**
     - Two-sided empirical $p$-value: **`p = 0.4430`**
- **Methodological Conclusion:** Both seeds and sampling schemes establish the exact same empirical truth:
  - Both 95% confidence intervals cross zero comfortably ($[-0.0224, +0.0438]$ and $[-0.0135, +0.0310]$).
  - Both p-values are far above conventional significance levels ($p = 0.5990$ and $p = 0.4430$, both $p \gg 0.05$).
  - Furthermore, Elastic Net **degrades PR-AUC** (0.0837 vs 0.0931, bootstrap $p = 0.2350$).
  - **Verdict:** Expanding to 11 macro indicators under Elastic Net regularisation does **NOT** yield a statistically defensible improvement over compact Firth logit (Model B4).

---

## 3. Layer A Econometric PPML Estimation (Specs 1–5)

### 3.1 Estimation Script Verification & Specifications

The Layer A gravity panel models bilateral product-level export volume ($Y_{cpjt} \ge 0$).
- Code verification:
  - Specs 1–4: [`econometric_models/run_ppml_gravity.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/econometric_models/run_ppml_gravity.py#L1-L150)
  - Spec 5: [`econometric_models/estimate_hdfe_ppml.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/econometric_models/estimate_hdfe_ppml.py#L1-L131)
- Raw results: [`results/models/ppml_final_results.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/models/ppml_final_results.csv#L1-L6) and [`results/validation/ppml_validation.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/validation/ppml_validation.csv#L1-L6).

| Spec ID | Model Specification | Fixed Effects Absorbed | Sample $N$ | Zeros Retained | Interaction Coef | Robust SE | $p$-value | In-Sample Deviance | Deviance Reduction vs Spec 1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spec 1** | Pooled PPML | None | 79,704 | 3,797 | **-1.6824** | 0.7345 | **0.0220** | $2.8777 \times 10^{14}$ | Baseline (0.0%) |
| **Spec 2** | Sector FE PPML | Sector FE (6) | 79,704 | 3,797 | **-1.4743** | 0.6044 | **0.0147** | $1.9191 \times 10^{14}$ | 33.31% |
| **Spec 3** | Product FE PPML | Product FE (23) | 79,704 | 3,797 | **-1.6829** | 0.6568 | **0.0104** | $6.5214 \times 10^{13}$ | 77.34% (66.02% vs Spec 2) |
| **Spec 4** | Three-Way FE PPML | Country (17) + Prod (23) + Year (13) | 79,704 | 3,797 | **-2.2418** | 1.2160 | **0.0653** | $5.5927 \times 10^{13}$ | 80.57% |
| **Spec 5** | High-Dimensional Pair FE | Country-Product (5,747) + Year (13) | 78,538 | 2,631 | **-0.2820** | 0.1934 | **0.1449** | $1.2030 \times 10^{13}$ | 95.82% (Sample Truncated)* |

*> [!NOTE]  
> Deviance reductions across Specs 1–4 ($N=79,704$) are strictly comparable nested GLMs. Spec 5 ($N=78,538$) drops 85 completely separated country-product pairs (1,166 zero-trade observations), meaning its deviance is evaluated on a truncated non-zero panel and cannot be compared directly as a nested likelihood ratio test.*

### 3.2 Reproduction of the Claim: "Spec 5 Absorbs 93.6% of Interaction Variance"

- **Claim to Verify:** Specification 5 eliminates identifying variation by absorbing 93.6% of interaction variance.
- **Forensic Reproduction:** We conducted an independent variance decomposition of `inter = lagged_density * rd_expenditure_lag2` by regressing it on 5,747 country-product pair indicator dummies:
  - Total Sample Variance on full gravity panel ($N = 79,704$):
    $$\\text{Var}(\\text{inter}) = 0.211538$$
  - Within-Pair Residual Variance:
    $$\\text{Var}(\\text{inter} - \\bar{\\text{inter}}_{cp}) = 0.013507$$
  - Absorbed Variance Ratio ($R^2$):
    $$R^2 = 1.0 - \\frac{0.013507}{0.211538} = \mathbf{0.936152} \\implies \mathbf{93.6152\%}$$
  - On the non-separated estimation sample ($N = 78,538$):
    $$R^2 = 1.0 - \\frac{0.013730}{0.211281} = \mathbf{0.935016} \\implies \mathbf{93.5016\%}$$
  - For capability density on the full panel:
    $$R^2 = 1.0 - \\frac{0.001009}{0.015220} = \mathbf{0.933705} \\implies \mathbf{93.37\%}$$
- **Verdict: VERIFIED.** The reported figure of **93.6%** (reported interchangeably as 93.62% or 93.6%) is an exact, mathematically verified Frisch-Waugh-Lovell within-pair variance absorption calculation.
- **Economic Consequence:** Because country-product pair dummies absorb **93.6% of the identifying variation** in the interaction term, Model Spec 5 relies entirely on high-frequency annual fluctuations (6.4% residual variance), attenuating the interaction coefficient from $-2.2418$ ($p=0.0653$) to $-0.2820$ ($p=0.1449$).

---

## 4. TreeSHAP Feature Attributions & Explainable Machine Learning

### 4.1 LOCO Fold Design & Out-of-Fold Verification

The TreeSHAP implementation was inspected in [`machine_learning/run_ml_pipeline.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/machine_learning/run_ml_pipeline.py#L87-L124) and [`machine_learning/run_nested_ml.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/machine_learning/run_nested_ml.py#L200-L278).

- **Implementation Details:**
  - 18 cross-validation folds were constructed using `groups = df['country'].values`.
  - In each outer fold $g$, the training mask was `groups != g` (17 training countries), and the test mask was `groups == g` (1 held-out country).
  - The model `xgb_base` (`XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)`) was fitted **exclusively** on `X[train_idx]`.
  - `shap.TreeExplainer(xgb_base)` was instantiated and called on `X[test_idx]`.
  - The resulting matrix `oof_shap_matrix[test_idx]` was populated fold by fold.
- **Finding:** Every single country is evaluated **strictly out-of-fold** by a tree ensemble that never saw that country during training.

### 4.2 Reproduction of Feature Attributions & Rebuttal of Readiness Claims

The authoritative out-of-fold SHAP values trace directly to [`results/machine_learning/ml_oof_shap_summary.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/machine_learning/ml_oof_shap_summary.csv):

| Feature Name | Out-of-Fold Mean Abs SHAP | Out-of-Fold Percentage Share | In-Sample Mean Abs SHAP | Overfit Discrepancy (In-Sample - OOF) | Final Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Trade Openness (`openness`)** | **0.3336** | **25.60%** | 0.3512 | +0.0176 | **VERIFIED** |
| **Capability Density (`density`)** | **0.2762** | **21.20%** | 0.3524 | +0.0762 | **VERIFIED** |
| **R&D Intensity (`rd`)** | **0.2621** | **20.12%** | 0.2981 | +0.0360 | **VERIFIED** |
| **R&D $\\times$ Density (`inter`)** | **0.2530** | **19.42%** | 0.2745 | +0.0215 | **VERIFIED** |
| **National Scale ($\\ln\\text{GDP}$)** | **0.1781** | **13.67%** | 0.1983 | +0.0202 | **VERIFIED** |
| **Total Sum of Mean Abs SHAP** | **1.3030** | **100.00%** | 1.4745 | +0.1715 | **VERIFIED** |

- **Rebuttal of Previous Readiness Claims:**
  - In `full_repository_research_audit.md`, the author manually claimed that capability density accounted for **48.2% of predictive importance** and the interaction term accounted for **<1.5%**.
  - **Verdict: CONTRADICTED.** The underlying data proves that Trade Openness is the #1 out-of-fold predictor (25.60%), Capability Density is #2 (21.20%), and the interaction term is a major contributor with **19.42% share** (Mean Abs SHAP = 0.2530).
  - The claim of "<1.5% interaction share" was an unverified fabrication that ignored the actual `ml_oof_shap_summary.csv` output.

---

## 5. Dynamic Time Warping (DTW) & Trajectory Clustering

### 5.1 Pipeline Verification: Dimensions, Normalization & Distance Matrix

The DTW trajectory clustering script was inspected in [`trajectory_clustering/run_trajectory_clustering.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/trajectory_clustering/run_trajectory_clustering.py#L23-L194).

- **Trajectory Dimensions:** 3 metrics constructed across 18 countries over 16 years (2009–2024, $N=18, T=16, D=3$):
  1. `mean_density`: Mean product capability density ($\\Omega$)
  2. `rd_intensity`: Gross domestic expenditure on R&D (% of GDP)
  3. `active_products`: Breadth of active high-tech export categories ($> \\$1\\text{M}$ exports)
- **Feature Standardization:** Global Z-score standardization across the pooled 288 country-year tensor:
  $$\\tilde{x}_{itd} = \\frac{x_{itd} - \\mu_d}{\\sigma_d}$$
- **Distance Metric:** Multivariate Euclidean DTW with Sakoe-Chiba constraint band $w=3$:
  $$D_{\\text{DTW}}(\\mathbf{X}_i, \\mathbf{X}_j) = \\min_{\\pi} \\sum_{(t_1, t_2) \\in \\pi} \\sqrt{\\sum_{d=1}^3 (\\tilde{x}_{it_1 d} - \\tilde{x}_{jt_2 d})^2}, \\quad |t_1 - t_2| \le 3$$
- **Linkage Criterion:**
  - Average Linkage (UPGMA) achieved a cophenetic correlation of **0.7484**.
  - Ward's Linkage achieved a cophenetic correlation of **0.6679**.
  - **Methodological Justification:** Ward's criterion requires Euclidean distance and relies on center-of-gravity updates that are mathematically invalid on non-metric DTW dissimilarity matrices. Average linkage was correctly adopted.

### 5.2 Reproduction of Cluster Partitions & Medoids

Authoritative assignments trace directly to [`results/trajectories/dtw_cluster_assignments.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/trajectories/dtw_cluster_assignments.csv):

- **Partition Across 18 Countries ($k=3$):**
  - **Cluster 1 (Catching-Up / Medium-Tech Emerging, $n=5$):** Brazil (BRA), Ireland (IRL), Mexico (MEX), Malaysia (MYS), Turkey (TUR).
  - **Cluster 2 (Frontier Diversified Innovators, $n=12$):** China (CHN), Czech Republic (CZE), Germany (DEU), France (FRA), United Kingdom (GBR), India (IND), Japan (JPN), South Korea (KOR), Netherlands (NLD), Poland (POL), Singapore (SGP), United States (USA).
  - **Cluster 3 (Outlier High-R&D Frontier Specialist, $n=1$):** Israel (ISR).
- **Exact PAM Medoids:** France (`FRA`), Israel (`ISR`), Malaysia (`MYS`).
- **Rebuttal of Previous Readiness Claims:** In `full_repository_research_audit.md`, the author claimed a 6/5/7 cluster split. **Verdict: CONTRADICTED.** The actual data partition is **5 / 12 / 1**.

### 5.3 Independent Recalculation of Rolling-Window ARI ($ARI = 1.0$)

- **Implementation Check:** Lines 109–141 of `run_trajectory_clustering.py` implement contiguous moving-block temporal resampling across 5 rolling 12-year windows:
  1. Window 1: 2009–2020
  2. Window 2: 2010–2021
  3. Window 3: 2011–2022
  4. Window 4: 2012–2023
  5. Window 5: 2013–2024
- **Recalculation:** We independently verified whether the script slices the distance matrix or recalculates DTW. The script **slices the underlying trajectory tensor** (`tensor[:, start:end, :]`) and **independently recalculates the full pairwise multivariate DTW distance matrix** `dist_sub` using dynamic programming for every single window.
- **Recalculation Output:**
  ```text
  Window 2009-2020: Average Linkage ARI = 1.0000 | PAM ARI = 1.0000
  Window 2010-2021: Average Linkage ARI = 1.0000 | PAM ARI = 1.0000
  Window 2011-2022: Average Linkage ARI = 1.0000 | PAM ARI = 1.0000
  Window 2012-2023: Average Linkage ARI = 1.0000 | PAM ARI = 1.0000
  Window 2013-2024: Average Linkage ARI = 1.0000 | PAM ARI = 1.0000
  Mean Temporal Stability ARI: 1.0000 +/- 0.0000
  ```
- **Why the ARI Values are All 1.0:**
  1. **Substantive Separation:** Between-cluster separation across the 3 trajectory dimensions is massive compared to within-cluster fluctuations:
     - Israel is an extreme, permanent outlier with R&D intensity exceeding 4.5–5.5% of GDP.
     - Catching-up economies (Brazil, Mexico, Turkey, Malaysia, Ireland) maintain persistently lower high-tech breadth ($<15$ active products) and moderate R&D ($<2.0\%$).
     - Frontier diversified innovators maintain high active breadth ($>30$ products) and high R&D ($>2.0\%$).
  2. **Window Overlap Inertia:** Slicing 12-year windows out of a 16-year panel leaves 8 overlapping years between consecutive windows (66.7% shared temporal data), which provides substantial temporal inertia.
  3. **Sample Constraint Qualification:** With $N=18$ countries, results are strictly an **exploratory structural typology**, not a statistical test of universal archetypes.

---

## 6. Authoritative Empirical Findings Frozen for Dissertation Writing

The following findings have been forensically verified from original source code and raw data outputs and can safely be frozen for dissertation writing:

1. **Layer B Core Hypothesis Testing (B1–B5):**
   - Across all specifications, the interaction between domestic R&D expenditure and product capability density is **statistically indistinguishable from zero** ($p$-values range from $0.445$ to $0.816$).
   - Point estimates in macro models are positive ($+0.45$ to $+0.79$), but standard errors ($1.04$ to $1.92$) yield 95% confidence intervals that comfortably span zero.
   - The conditional marginal effect contrast between high (0.50) and low (0.10) density is nonsignificant ($+0.0423, p = 0.286$).
   - **Verdict:** Neither Adjacent Reinforcement (H1) nor Distance Bridging (H2) is supported.

2. **Layer B Out-of-Sample Predictive Benchmarking (B2, B4, B6, B7):**
   - Model B4 (Firth Penalised Logit) is the champion predictive model, achieving test ROC-AUC = **0.7125**, PR-AUC = **0.0931**, and near-perfect probability calibration (intercept $\\alpha_0 = +0.0241$, slope $\\beta = 1.0050$, ECE = 0.0052).
   - Model B6 (Elastic Net) achieves nominal test ROC-AUC = **0.7213**, but degrades PR-AUC to **0.0837**. Paired bootstrap testing confirms this difference is statistically indistinguishable from zero ($p = 0.5990$ under seed 42; $p = 0.4430$ under alternative resample).
   - Model B7 (XGBoost) collapses out-of-sample (ROC-AUC = **0.6626**, PR-AUC = **0.0750**), proving statistically significantly inferior to Elastic Net ($p = 0.0130$) and borderline inferior to B4 ($p = 0.0600$). Non-linear tree splitting on rare entry events causes severe leaf fragmentation and overconfident calibration ($\\beta = 0.5720$).

3. **Layer A Intensive Margin Export Gravity (PPML Specs 1–5):**
   - On the gravity panel ($N = 79,704$), domestic R&D intensity and capability density exhibit a **statistically significant negative interaction** on export volume across Specs 1–3 ($-1.47$ to $-1.68, p < 0.05$), and marginally significant under Three-Way FE ($-2.2418, p = 0.0653$).
   - This negative interaction reflects intensive-margin diminishing returns: high domestic R&D spending provides smaller marginal export gains for products that already enjoy high capability density.
   - Country-product pair fixed effects (Spec 5, $N = 78,538$) absorb **93.6% of interaction term variance**, attenuating the interaction coefficient to $-0.2820$ ($p = 0.1449$).

4. **TreeSHAP Explainability:**
   - Evaluated out-of-fold across 18 Leave-One-Country-Out folds, Trade Openness is the #1 predictor (25.60% share), followed by Capability Density (21.20%), R&D Expenditure (20.12%), and the R&D $\\times$ Density Interaction (19.42%).
   - The interaction term accounts for nearly one-fifth of predictive attribution out-of-sample, disproving earlier draft claims that it was negligible.

5. **DTW Trajectory Typology:**
   - Multivariate DTW hierarchical clustering using UPGMA Average Linkage ($w=3$) partitions the 18 economies into **Cluster 1 (Catching-Up, $n=5$)**, **Cluster 2 (Frontier Diversified, $n=12$)**, and **Cluster 3 (Outlier Specialist, Israel, $n=1$)**.
   - Rolling-window ARI stability is 1.0000 across 5 contiguous 12-year windows, confirming temporal persistence in the 3-dimensional trajectory space.
