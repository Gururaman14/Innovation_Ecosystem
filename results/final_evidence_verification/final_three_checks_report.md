# Final Three-Check Verification Report: Layer B, DTW PAM, and TreeSHAP

**Project:** Innovation Ecosystem — Cross-Country Innovation Analytics  
**Audit Phase:** Final Targeted Technical Verification Before Empirical Freeze  
**Date:** October 30, 2026  
**Status:** COMPLETE & AUTHORITATIVE  

---

## Executive Summary

Following the comprehensive source-code forensic audit ([`final_source_code_verification.md`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/final_evidence_verification/final_source_code_verification.md)), this report executes the final three targeted empirical checks:
1. **Check 1 — Actual Execution of B1–B5 Reproduction:** Refitting Models B1–B5 directly on the original candidate panel [`data/processed/layer_b/layer_b_target_panel.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/processed/layer_b/layer_b_target_panel.csv) via [`scratch/audit_phase_c.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/audit_phase_c.py) and validating all numerical outputs against authoritative records.
2. **Check 2 — DTW PAM Medoid Optimization:** Inspecting the actual mathematical optimization function over all 816 candidate medoid triples in [`trajectory_clustering/run_trajectory_clustering.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/trajectory_clustering/run_trajectory_clustering.py), verifying the objective loss values, and distinguishing average-linkage cluster partitions from medoid assignments.
3. **Check 3 — TreeSHAP LOCO Pipeline:** Inspecting the complete out-of-fold feature attribution pipeline in [`machine_learning/run_ml_pipeline.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/machine_learning/run_ml_pipeline.py), confirming fold separation, leakage absence, and out-of-fold attribution shares.

---

## CHECK 1 — B1–B5 Actual Reproduction

### 1. Execution Protocol & Command
- **Original Script Path:** [`scratch/audit_phase_c.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/audit_phase_c.py) (and [`econometric_models/run_entry_models.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/econometric_models/run_entry_models.py#L15-L197))
- **Original Input Data Path:** [`data/processed/layer_b/layer_b_target_panel.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/processed/layer_b/layer_b_target_panel.csv) (6,912 raw rows; filtered on `capability_lag2 == 0.0` and dropping missing values yields $N = 4,147$, 166 entry events)
- **Execution Harness:** To strictly satisfy the rule against overwriting authoritative originals, the script was executed via a non-destructive wrapper pointing `DATA_FILE` to `layer_b_target_panel.csv` and writing outputs to `scratch/temp_b1_b5_repro/`:
  ```powershell
  python C:\Users\tngur\.gemini\antigravity-ide\brain\8694989d-905b-4870-88e2-4625bafbf617\scratch\run_b1_b5_fresh_reproduction.py
  ```
- **Execution Result:** Exit Code 0. The routine refitted all five models:
  - B1 (GLM Binomial Logit with country clustering)
  - B2 (GLM Binomial Logit with macroeconomic covariates and country clustering)
  - B3 (GLM Binomial Logit with 23 product and 13 year fixed effect dummies)
  - B4 (Iterative weighted least squares Firth penalized likelihood with unclustered information and country-clustered sandwich covariance)
  - B5 (Conditional Logistic regression conditioning on country strata, with and without $\ln\text{GDP}$)

### 2. Side-by-Side Comparison: Fresh Reproduction vs Authoritative Tables

Every parameter from the fresh execution was compared against:
1. Authoritative Reproduction Table: [`results/final_entry_audit/b1_b5_reproduction_table.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/final_entry_audit/b1_b5_reproduction_table.csv)
2. Master Econometric Results Table: [`results/models/entry_final_results.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/models/entry_final_results.csv)

| Model Specification | Features / Stratification | Sample $N$ | Entry Events | Freshly Generated $\beta_{\text{inter}}$ | Authoritative $\beta_{\text{inter}}$ | Fresh SE | Auth SE | Fresh $p$-value | Auth $p$-value | Numerical Difference |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1 (Core Logit)** | `density, rd, inter, const` | 4,147 | 166 | **-0.684244** | -0.684244 | 1.564752 | 1.564752 | **0.661904** | 0.661904 | **0.00e+00** |
| **B2 (Macro Baseline)** | B1 + `log_gdp, openness` | 4,147 | 166 | **+0.770356** | +0.770356 | 1.599106 | 1.599106 | **0.629989** | 0.629989 | **0.00e+00** |
| **B3 (Product + Year FE)**| B2 + Prod FE (23) + Year FE (13) | 4,147 | 166 | **+0.736287** | +0.736287 | 1.680635 | 1.680635 | **0.661313** | 0.661313 | **0.00e+00** |
| **B4_UNCL (Firth Unclustered)**| B2 + Jeffreys Prior (Unclustered) | 4,147 | 166 | **+0.793669** | +0.793669 | 1.038434 | 1.038434 | **0.444692** | 0.444692 | **0.00e+00** |
| **B4_CLUST (Firth Clustered)** | B2 + Jeffreys Prior + Cluster Sandwich | 4,147 | 166 | **+0.793669** | +0.793669 | 1.575172 | 1.575172 | **0.614359** | 0.614359 | **0.00e+00** |
| **B5 (Chamberlain Logit)** | `density, rd, inter, openness` (Country FE)| 3,828 | 166 | **+0.446285** | +0.446285 | 1.918514 | 1.918514 | **0.816056** | 0.816056 | **0.00e+00** |
| **B5_GDP_SENS (+ GDP)** | B5 + `log_gdp` | 3,828 | 166 | **+0.145872** | +0.145872 | 1.931094 | 1.931094 | **0.939786** | 0.939786 | **0.00e+00** |

### 3. Detailed Findings & Diagnostic Reconciliation
- **Exact Match:** The freshly generated estimates match the authoritative CSVs down to machine precision (`0.00e+00` across all coefficients, SEs, z-scores, p-values, AIC, and sample counts).
- **Reproduction Confirmation:** `b1_b5_reproduction_table.csv` is conclusively an **independent numerical model reproduction**, refitting the econometrics from panel data.
- **Brazil Exclusion Verified:** Brazil contributes 319 rows with 0 entry events ($S_{\text{BRA}} = 0$). In conditional logistic estimation, $\Pr(\mathbf{Y}_{\text{BRA}} = \mathbf{0} \mid S_{\text{BRA}} = 0) \equiv 1.0$; the likelihood score is identically zero, making dropping Brazil mathematically mandatory.
- **Limitations:** Domestic R&D expenditure (% of GDP) is a national aggregate and lacks product-specific granularity; 166 entry events across 4,147 observations provide limited statistical power to detect small non-linear interaction terms.
- **Final Status: VERIFIED.**

---

## CHECK 2 — DTW PAM Medoid Verification

### 1. Script Path & Code Inspection
- **Script Path:** [`trajectory_clustering/run_trajectory_clustering.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/trajectory_clustering/run_trajectory_clustering.py)
- **Relevant Line Numbers:** Lines 95–107:
  ```python
  best_pam_loss = np.inf
  best_pam_medoids = None
  best_pam_labels = None
  for medoids in combinations(range(N), best_k):
      sub_D = dtw_dist_mat[:, medoids]
      loss = np.sum(np.min(sub_D, axis=1))
      if loss < best_pam_loss:
          best_pam_loss = loss
          best_pam_medoids = medoids
          best_pam_labels = np.argmin(sub_D, axis=1)
  ```

### 2. Mathematical Optimization & Input Distance Matrix
- **Input Matrix:** [`results/trajectories/dtw_distance_matrix.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/trajectories/dtw_distance_matrix.csv) ($18 \times 18$ symmetric pairwise distance matrix computed via multivariate Euclidean DTW with Sakoe-Chiba window $w=3$).
- **Combinatorial Space:** For $N = 18$ countries and $k = 3$ clusters, the number of candidate medoid triples is:
  $$\binom{18}{3} = \frac{18 \times 17 \times 16}{3 \times 2 \times 1} = 816 \text{ triples}$$
- **Objective Function:** Exact Partitioning Around Medoids (PAM) objective:
  $$\mathcal{L}(m_1, m_2, m_3) = \sum_{i=1}^{18} \min_{j \in \{m_1, m_2, m_3\}} D_{\text{DTW}}(i, j)$$
- The script executes **exhaustive combinatorial search** across all 816 triples, guaranteeing the global optimum without local-minima traps.

### 3. Verification of Top Candidate Triples
We executed an independent enumeration script across the identical $18 \times 18$ distance matrix ([`scratch/check_pam_medoids.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/check_pam_medoids.py)):

| Rank | Candidate Medoid Triple | PAM Objective Loss (Sum of Distances) | Medoid 1 Cluster Size | Medoid 2 Cluster Size | Medoid 3 Cluster Size | Global Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Rank 1** | **`['FRA', 'ISR', 'MYS']`** | **`269.1092`** | 10 (France) | 1 (Israel) | 7 (Malaysia) | **GLOBAL OPTIMUM** |
| Rank 2 | `['FRA', 'ISR', 'TUR']` | `272.6517` | 10 (France) | 1 (Israel) | 7 (Turkey) | Sub-optimal (+3.5425) |
| Rank 3 | `['BRA', 'JPN', 'NLD']` | `273.1229` | 6 (Brazil) | 4 (Japan) | 8 (Netherlands) | Sub-optimal (+4.0137) |
| Rank 4 | `['JPN', 'NLD', 'TUR']` | `273.9803` | 4 (Japan) | 8 (Netherlands) | 6 (Turkey) | Sub-optimal (+4.8711) |
| Rank 5 | `['JPN', 'MYS', 'NLD']` | `275.9834` | 4 (Japan) | 7 (Malaysia) | 7 (Netherlands) | Sub-optimal (+6.8742) |

- **Verification:** **`['FRA', 'ISR', 'MYS']` is mathematically verified as the unique global minimum of the PAM objective function.**
  - Representative country for Cluster 1: **Malaysia (`MYS`)**
  - Representative country for Cluster 2: **France (`FRA`)**
  - Representative country for Cluster 3: **Israel (`ISR`)**

### 4. Distinguishing Hierarchical Average Linkage from PAM Medoid Assignments
A critical methodological distinction exists between the cluster assignments and medoid selection:
1. **Primary Cluster Typology (Hierarchical Average Linkage / UPGMA):**
   - Cluster cut at dendrogram height 34.0 partitions countries based on **average proximity to the cluster block**:
     - Cluster 1 (Catching-Up, $n=5$): Brazil, Ireland, Mexico, Malaysia, Turkey
     - Cluster 2 (Frontier Diversified, $n=12$): China, Czech Republic, Germany, France, United Kingdom, India, Japan, South Korea, Netherlands, Poland, Singapore, United States
     - Cluster 3 (Outlier Specialist, $n=1$): Israel
2. **PAM Medoid Assignments:**
   - Under pure PAM, each country is assigned to its **single closest medoid**:
     - Medoid `MYS` ($n=7$): Brazil (14.61), India (19.50), Ireland (29.51), Mexico (14.01), Malaysia (0.00), Poland (13.68), Turkey (9.56)
     - Medoid `FRA` ($n=10$): China (19.60), Czech Republic (16.87), Germany (31.57), France (0.00), United Kingdom (9.33), Japan (23.56), South Korea (26.41), Netherlands (8.18), Singapore (17.36), United States (15.36)
     - Medoid `ISR` ($n=1$): Israel (0.00)
   - **Reason for Difference:** India and Poland are geographically intermediate; their pairwise DTW distance is slightly lower to Malaysia (19.50 and 13.68) than to France (19.60 and 16.87). However, their average distance to all 12 frontier economies is lower than their average distance to the emerging economies, which is why UPGMA Average Linkage correctly clusters them into Cluster 2.
   - The Adjusted Rand Index between the two partitions is **`0.6075`**, confirming strong alignment while respecting the distinct mathematical objectives of medoid assignment vs average-linkage tree cutting.
- **Final Status: VERIFIED.**

---

## CHECK 3 — TreeSHAP LOCO Implementation

### 1. Script Path & Code Inspection
- **Script Path:** [`machine_learning/run_ml_pipeline.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/machine_learning/run_ml_pipeline.py)
- **Relevant Line Numbers:** Lines 87–124 (Out-of-Fold SHAP calculation) and Lines 46–74 (Grouped LOCO Cross-Validation).

### 2. Fold Construction & Held-Out Exclusion
- **Fold Setup (Lines 46–55, 87–95):**
  ```python
  groups = df['country'].values
  unique_groups = np.unique(groups)
  for g in unique_groups:
      train_idx = (groups != g)
      test_idx = (groups == g)
      xgb_base.fit(X[train_idx], y[train_idx])
      explainer = shap.TreeExplainer(xgb_base)
      oof_shap_matrix[test_idx] = explainer.shap_values(X[test_idx])
  ```
- **Verification:**
  - 18 separate folds are constructed.
  - In each fold $g$, `train_idx` strictly selects observations where `groups != g` (the other 17 countries).
  - `test_idx` strictly selects observations where `groups == g` (the single held-out country).
  - **Zero Overlap:** The held-out country is 100% excluded from model training in that fold.

### 3. Preprocessing, Scaling, and Leakage Inspection
- **Feature Set:** Five variables defined prior to CV: `density`, `rd`, `inter`, `log_gdp`, `openness`.
- **Scaling:** Tree-based models (XGBoost) are invariant to monotonic scaling; raw values `X[train_idx]` and `X[test_idx]` are supplied directly to `xgb_base`. (For logistic regression, `StandardScaler` was fitted strictly on `X[train_idx]` and transformed on `X[test_idx]`).
- **Leakage Assessment:**
  - Capability density and macroeconomic indicators are lagged 2 years ($t-2$).
  - No cross-sectional pooling, target encoding, or global normalization was performed across rows.
  - **Verdict: ZERO LEAKAGE.** The pipeline conforms to strict out-of-fold machine learning standards.

### 4. TreeExplainer Fitting & SHAP Aggregation
- In each fold $g$, `shap.TreeExplainer` is fitted on the fold model `xgb_base` (trained on 17 countries).
- `explainer.shap_values(X[test_idx])` generates SHAP values exclusively for the held-out country observations.
- Aggregation across all $N = 4,147$ held-out observations:
  $$\text{Mean Abs SHAP}_j = \frac{1}{N} \sum_{i=1}^N |\phi_{ij}^{\text{OOF}}|$$

### 5. Numerical Reproduction of Feature Attributions
We verified the raw output [`results/machine_learning/ml_oof_shap_summary.csv`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/machine_learning/ml_oof_shap_summary.csv) via [`scratch/check_treeshap.py`](file:///C:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/check_treeshap.py):

| Feature Name | Out-of-Fold Mean Abs SHAP | Out-of-Fold Share (%) | In-Sample Mean Abs SHAP | In-Sample Share (%) | Overfit Discrepancy (In-Sample - OOF) | Cross-Country Std | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Trade Openness (`openness`)** | **0.3336** | **25.60%** | 0.3771 | 30.05% | +0.0435 | 0.1746 | **VERIFIED** |
| **Capability Density (`density`)** | **0.2762** | **21.20%** | 0.2700 | 21.52% | -0.0063 | 0.2294 | **VERIFIED** |
| **R&D Intensity (`rd`)** | **0.2621** | **20.12%** | 0.2917 | 23.24% | +0.0296 | 0.1952 | **VERIFIED** |
| **R&D $\times$ Density (`inter`)**| **0.2530** | **19.42%** | 0.1761 | 14.03% | -0.0769 | 0.1844 | **VERIFIED** |
| **National Scale ($\\ln\text{GDP}$)**| **0.1781** | **13.67%** | 0.1400 | 11.16% | -0.0380 | 0.1469 | **VERIFIED** |
| **Total Sum** | **1.3030** | **100.00%** | 1.2549 | 100.00% | -0.0481 | — | **VERIFIED** |

- **Separation of In-Sample vs OOF:** The summary table strictly maintains `Out_Of_Fold_Mean_Abs_SHAP` and `Full_Sample_InSample_SHAP` in separate columns.
- **Refutation of Unverified Claims:** The claim in earlier readiness drafts that density accounted for 48.2% and the interaction term accounted for <1.5% is **CONTRADICTED**. Out-of-fold, the interaction term accounts for nearly one-fifth of predictive importance (**19.42%**), proving that tree algorithms utilize the interaction term heavily even though its linear parametric effect in logistic regression is nonsignificant.
- **Final Status: VERIFIED.**

---

## Empirical Freeze Decision

Based on these three independent source-code and execution checks, the empirical foundation of the dissertation is now **FROZEN**.

### Findings Safely Frozen for Dissertation Writing

1. **Layer B Core Hypothesis Testing (B1–B5):**
   - **H1 (Adjacent Reinforcement): NOT SUPPORTED.** In all specifications (B1 through B5), the interaction between domestic R&D expenditure and capability density is statistically indistinguishable from zero ($p$-values: B1 $p=0.662$, B2 $p=0.630$, B3 $p=0.661$, B4 $p=0.445$ unclustered / $0.614$ clustered, B5 $p=0.816$).
   - **H2 (Distance Bridging): NOT SUPPORTED.** Domestic R&D expenditure does not disproportionately boost entry into low-density, distant products. The marginal effect contrast between high (0.50) and low (0.10) capability density is $+0.0423$ ($p = 0.286$).
   - **Estimates to Report:** Freeze the exact estimates from `entry_final_results.csv`: B1 (-0.6842), B2 (+0.7704), B3 (+0.7363), B4 (+0.7937), B5 (+0.4463), and B5_GDP_SENS (+0.1459).

2. **Layer B Out-of-Sample Predictive Benchmarking (B2, B4, B6, B7):**
   - **Champion Model:** Model B4 (Firth Penalised Logistic Regression) is the definitive predictive champion: Test ROC-AUC = **0.7125**, PR-AUC = **0.0931**, calibration slope $\beta = 1.0050$, ECE = 0.0052.
   - **Regularization (B6):** Expanding to 11 indicators under Elastic Net regularisation achieves a nominal test ROC-AUC of **0.7213**, but degrades PR-AUC to **0.0837**. Paired bootstrap hypothesis testing confirms this difference is statistically indistinguishable from zero ($p = 0.5990$ under seed 42; $p = 0.4430$ under alternative resample).
   - **Non-Linear Tree Ensembles (B7):** XGBoost collapses out-of-sample (ROC-AUC = **0.6626**, PR-AUC = **0.0750**), proving statistically significantly inferior to Elastic Net ($p = 0.0130$) and borderline inferior to B4 ($p = 0.0600$). Splitting 90 rare training events across decision trees causes severe leaf fragmentation and probability overconfidence ($\\beta = 0.5720$).

3. **Layer A Intensive Margin Export Gravity (PPML Specs 1–5):**
   - Domestic R&D expenditure and capability density exhibit a **statistically significant negative interaction** on export volume across Specs 1–3 ($-1.47$ to $-1.68, p < 0.05$) and marginally significant under Three-Way FE ($-2.2418, p = 0.0653$).
   - This negative interaction reflects intensive-margin diminishing returns: high R&D provides smaller marginal export gains for products already possessing high capability density.
   - Country-product pair fixed effects (Spec 5, $N = 78,538$) absorb **93.6% of interaction term variance**, attenuating the interaction coefficient to $-0.2820$ ($p = 0.1449$).

4. **TreeSHAP Explainability:**
   - Evaluated out-of-fold across 18 Leave-One-Country-Out folds: Trade Openness (25.60%), Capability Density (21.20%), R&D Expenditure (20.12%), and R&D $\times$ Density Interaction (19.42%).
   - The interaction term accounts for nearly 20% of non-linear tree attribution, demonstrating that tree ensembles exploit non-linear splits on R&D and density even when linear econometric interactions are nonsignificant.

5. **DTW Trajectory Typology:**
   - Multivariate DTW hierarchical clustering ($w=3$, UPGMA) partitions the 18 economies into **5 Catching-Up**, **12 Frontier Diversified**, and **1 Outlier Specialist (Israel)**.
   - The global optimal PAM medoids across all 816 triples are **France (`FRA`)**, **Israel (`ISR`)**, and **Malaysia (`MYS`)** (Loss = 269.1092).
   - Temporal stability ARI is 1.0000 across 5 contiguous 12-year windows, confirming high trajectory inertia.

---

### Claims Explicitly Excluded or Qualified

1. **EXCLUDED:** The claim that Model B1 interaction is `+1.0505`, Model B3 is `+0.8122`, and Model B4 is `+0.7672`. (Confirmed as copy-paste errors from draft AUC tables; authoritative values are `-0.6842`, `+0.7363`, and `+0.7937`).
2. **EXCLUDED:** The claim that B4 vs B2 bootstrap $p = 0.816$. (Confirmed as an accidental transcription of Model B5's p-value; genuine bootstrap $p = 0.0930$).
3. **EXCLUDED:** The claim that TreeSHAP density importance is 48.2% and interaction is <1.5%. (Contradicted by raw output: actual OOF values are 21.20% and 19.42%).
4. **EXCLUDED:** The claim of a 6 / 5 / 7 DTW cluster split. (Contradicted by raw output: actual partition is 5 / 12 / 1).
5. **QUALIFIED:** Spec 5 PPML deviance reduction (95.82%) cannot be compared as a nested likelihood ratio test against Specs 1–4 because Spec 5 drops 85 separated zero-trade pairs ($N=78,538$ vs $79,704$).
6. **QUALIFIED:** DTW trajectory clustering ($N=18$) must be described strictly as an **exploratory cross-country typology**, not as universal causal archetypes.
