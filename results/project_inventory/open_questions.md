# Open Questions, Methodological Contradictions, and Decision Register
## Phase 0: Master Project Inventory — Innovation Ecosystem Research

This document catalogs every verified discrepancy, missing artifact, unresolved methodological tension, and architectural decision uncovered during the Phase 0 audit of the `Innovation_Ecosystem` repository.

---

### 1. Specification Mismatch in Layer A PPML Model A2
- **Previous Claim:** Several narrative documents (including `results/week6/chapter3_drafting_evidence.md` line 199, `final_evidence_audit.md`, and earlier assistant summaries) stated that PPML Specification 2 incorporated *"Country-Product Fixed Effects ($\gamma_{cp}$) and Year Fixed Effects ($\delta_t$)"* with standard errors *"clustered at the country-product level"*.
- **Ground Truth Verified in Code:** Inspection of `scripts/run_econometric_models.py` (lines 222–233) and `results/week5/models/layer_a_ppml_table.csv` confirms that Model A2 actually implements:
  - **Sector Fixed Effects:** 6 dummy variables for the 7 broad sectors (`category`).
  - **Year Fixed Effects:** 13 dummy variables for the 14 estimation years (2012–2024, reference 2011).
  - **Standard Error Clustering:** Clustered at the **Country level ($G=18$)**, exactly identical to Specification 1.
- **Root Cause:** A full country-product fixed-effects model across 79,704 observations would require 5,832 dummy variables, which standard `statsmodels.GLM` cannot invert without specialized high-dimensional algorithms (`pyhdfe` or Stata `reghdfe`). The script author substituted sector dummies without updating the dissertation narrative.
- **Action Required for Phase 1:** Correct the dissertation methodology text to describe the actual Sector + Year FE model, or decide whether to implement true high-dimensional country-product fixed effects using an appropriate package.

---

### 2. Status of Missing Artifacts Cited in Metadata and Earlier Reports
- **Artifact 1: `results/FINAL_REPORT.md`**
  - *Status:* **MISSING ON DISK.**
  - *Context:* This file was cited in IDE metadata and referenced in past session notes. A thorough directory search confirmed it does not exist anywhere in the repository.
  - *Conclusion:* Any reference to `FINAL_REPORT.md` was premature or based on an unsaved draft.
- **Artifact 2: `chapter_3_methodology.md`**
  - *Status:* **MISSING AS A STANDALONE FILE.**
  - *Context:* Earlier prompts and reports asserted that Chapter 3 had been completed as a 5,874-word standalone chapter file.
  - *Ground Truth:* The actual file in the repository is `results/week6/chapter3_drafting_evidence.md` (5,297 words). This document is explicitly subtitled *"Status: Audited Evidence Package for Chapter 3 Review (Not a Finished Chapter)"*.
  - *Conclusion:* Chapter 3 has not yet been assembled into a finalized chapter markdown file.

---

### 3. Divergent Hypothesis Numbering Across Project Artifacts
- **Proposal & Chapter 2 (`chapter_2_final_submitted_1600.md`):**
  - *Hypothesis 1 (Adjacent Reinforcement):* $\beta_{\text{inter}} > 0$. National R&D is complementary to local productive knowledge, reinforcing entry at high density.
  - *Hypothesis 2 (Compensatory / Distance-Bridging):* $\beta_{\text{rd}} > 0$ and $\beta_{\text{inter}} \le 0$. National R&D enables countries to leap into distant high-tech products at low density.
- **Econometric Scripts & Diagnostics (`run_econometric_models.py`, `final_evidence_audit.md`):**
  - *Hypothesis 1 (Capability Primacy):* $\beta_{\text{density}} > 0$. Density main effect is positive.
  - *Hypothesis 2 (Ecosystem Synergy):* $\beta_{\text{inter}} > 0$. Interaction term is positive.
- **Risk:** Discussing "Hypothesis 1" creates confusion between the capability density main effect and the adjacent reinforcement interaction term.
- **Action Required for Phase 1:** Reconcile and lock the formal hypothesis numbering before writing Chapter 4 (Results).

---

### 4. Implementation Gap: Dynamic Time Warping (DTW) Trajectory Clustering
- **Approved Title:** *"An Explainable Data Analytics Framework for Cross-Country Innovation Analytics Using Gradient Boosting and Trajectory Clustering"*
- **Ground Truth Verified in Code:** A full-repository regex and AST search confirms that **0% of DTW or trajectory clustering is implemented**.
  - There are no DTW calculation scripts.
  - There are no distance matrices or time-series clustering pipelines.
  - There are no cluster assignments, silhouette validations, or trajectory visualizations.
- **Current State:** The repository contains machine learning benchmarks (Logit, Random Forest, XGBoost) and SHAP feature importance, but the entire clustering half of the dissertation title is unexecuted.
- **Decision Required for Phase 1:** Determine whether to build a lightweight, defensible DTW clustering module (e.g. clustering countries by their 16-year SHAP or density-R&D trajectories using `tslearn` or `fastdtw`), or adjust the dissertation scope/title.

---

### 5. Machine Learning Validation Leakage vs Preprocessing Boundaries
- **Leave-One-Country-Out Evaluation:** The 18-fold Grouped CV in `run_sensitivity_analysis.py` strictly holds out all observations for a given country during model training, predicting out-of-fold probabilities.
- **Upstream Network Information Sharing:**
  - Balassa RCA denominators ($\sum_c X_{cpt} / \sum_c X_{ct}$) were computed across the full 18-country cohort.
  - LOCO proximity ($\phi_{-c}$) explicitly excises focal country $c$, which eliminates direct circularity for $c$, but uses all other 17 countries pooled across the panel.
  - The complete-case filtering ($N=4,147$) was conducted before the CV loop.
- **SHAP Computation Discrepancy:** The SHAP values reported in `ml_feature_importance.csv` were generated from an XGBoost model fitted to the **entire dataset ($N=4,147$)**, not computed out-of-fold or averaged across the 18 folds.
- **Action Required for Phase 1:** In any journal manuscript, clarify that ML is used as a predictive diagnostic benchmark rather than a causal estimator, and note that SHAP values reflect global feature importance on the full sample.

---

### 6. Missingness Mechanism in Extended Ecosystem Controls
- **Indicator Attrition:**
  - `manufacturing_value_added_lag2`: 15 missing rows ($N=4,132$).
  - `tertiary_enrolment_lag2`: 336 missing rows ($N=3,811$).
  - `patent_resident_lag2`: 396 missing rows ($N=3,751$).
  - `researchers_rd_lag2`: 648 missing rows ($N=3,499$).
- **Severe Country Drop:** Israel (ISR) has all 204 observations missing for `researchers_rd_lag2`. Brazil has 181 missing, India has 178 missing, and GBR has 85 missing.
- **Bundle Strategy in Code:** To prevent dropping Israel entirely, the script authors created `B2_Combined_Ecosystem` by bundling only Manufacturing, Tertiary, and Patents ($N=3,434$), intentionally excluding Researchers.
- **Implication:** The sensitivity analysis is conditional on varying subsamples. The nonsignificant interaction across these specifications ($p=0.12$ to $0.74$) confirms robustness across different country-year samples, but sample composition changes must be acknowledged.

---

### 7. Support Boundary Violation in Density-Only Threshold 1.2
- **Finding:** In `Density_Only_RCA_1.2` (where the capability threshold is raised to 1.2), the maximum observed density in the estimation sample drops to **0.4722**.
- **Issue:** Evaluating the conditional Average Marginal Effect (AME) of R&D at $\Omega = 0.50$ results in evaluating a point outside the empirical support of the data ($0.50 > 0.4722$).
- **Action Required:** When tabulating sensitivity results, flag $\Omega = 0.50$ in this model as an out-of-support extrapolation, or report the contrast at the 90th percentile (e.g. $\Omega = 0.35$).

---

### 8. Event Sparsity and Quasi-Complete Separation in Sector-Level Estimations
- **Finding:** The distribution of the 166 entry events across the 7 sectors is highly uneven:
  - Instruments: 39 events / 968 obs ($4.03\%$)
  - Electrical Machinery: 35 events / 703 obs ($4.98\%$)
  - Computers: 31 events / 710 obs ($4.37\%$)
  - Telecom: 23 events / 562 obs ($4.09\%$)
  - Advanced Machinery: 18 events / 563 obs ($3.20\%$)
  - Aerospace: 15 events / 312 obs ($4.81\%$)
  - Pharmaceuticals: **5 events / 329 obs ($1.52\%$)**
- **Risk:** With only 5 entry events in Pharmaceuticals, any sector-stratified model with 5 predictors has an Events-Per-Variable (EPV) ratio of 1.0, creating extreme finite-sample bias and quasi-complete separation.
- **Conclusion:** Sector heterogeneity should be analyzed using pooled models with sector interaction terms or Firth penalized models rather than separate unpenalized regressions.
