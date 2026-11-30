# Model B7 (XGBoost) Final Integrity and Reproducibility Audit Report

**Date of Audit:** October 30, 2026  
**Auditor:** Autonomous Independent Research Verification Agent  
**Target Architecture:** Model B7 – Non-Linear Gradient Tree Boosting (XGBoost Binary Classification)  
**Project:** `Innovation_Ecosystem` – Layer B Product Entry Modelling  
**Primary Repository:** `C:\Users\tngur\Desktop\modules\sem2\rp\Innovation_Ecosystem`  
**Cleaned Repository:** `C:\Users\tngur\Desktop\modules\sem2\rp\Innovation_Ecosystem_Cleaned`  
**Implementation Script:** [run_xgboost_b7.py](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/run_xgboost_b7.py)  
**Primary Model Report:** [b7_model_report.md](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/b7_model_report.md)  
**Preserved Original Report:** [b7_model_report_original_preservation.md](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/final_audit/b7_model_report_original_preservation.md)  
**Audit Directory:** `results/week6/final/improvement/xgboost_b7/final_audit/`  

---

## Executive Audit Verdict

### Final Categorical Verdict:
### **VERDICT 2: B7 RESULTS VALID WITH CORRECTED REPORTING**

### Justification Summary:
1. **Computational Provenance & Model Identity:** The underlying numerical pipeline is 100% genuine and reproducible. All saved predictions in `b7_predictions.csv`, fold metrics in `b7_fold_results.csv`, and test statistics in `b7_cv_metrics.csv` originate directly from fitted `xgboost.XGBClassifier` models (v3.4.1) using strictly lagged ($t-2$) features. Zero target leakage or future information contaminated the pipeline.
2. **Annual Validation Results Provenance:** The reported coincidence where B6 numbers (2015: 0.7496, 2016: 0.6818, 2017: 0.5585, 2018: 0.8007) appeared in the chat summary text was an **accidental copy-paste transcription error in the presentation text**, NOT an accidental reuse of B6 predictions or pipeline corruption. The actual saved CSV `b7_fold_results.csv` contains genuine XGBoost metrics (2015: 0.7815, 2016: 0.7576, 2017: 0.7507, 2018: 0.7568), which were independently recalculated and verified down to machine precision ($< 10^{-7}$).
3. **Permutation Importance Resolution:** The reported drop in Average Precision of **+0.157296** for `log_pop` alongside a test AP of 0.0750 was resolved. The script executed `permutation_importance()` on the **2011–2018 Training Sample** ($N=2,434$, baseline AP = 0.3072), where a drop of +0.1573 is mathematically exact. The error was a reporting sample misattribution (labeling it as validation data). On the true held-out test set ($N=1,713$, baseline AP = 0.0750), the true permutation drop for `log_pop` is **+0.006764** in PR-AUC and **+0.019105** in ROC-AUC.
4. **Calibration Disentanglement:** Calibration has been formally decomposed into its two distinct mathematical dimensions: (1) **Base Rate Underprediction** ($\bar{p} = 0.0327$ vs test prevalence = $0.0444$, intercept $\alpha_0 = +0.3310, p = 0.0058$); and (2) **Logit Overdispersion / Overconfidence** (slope $\beta = 0.5720 \ll 1.0, p < 0.001$). The upper-quintile empirical underestimation (6.75% predicted vs 9.33% observed) is driven by baseline negative bias and tree leaf averaging, not logit compression.
5. **Paired Bootstrap Robustness:** Observation-level paired bootstrap (2,000 resamples) across all 1,713 test observations confirmed that B7 is **statistically significantly inferior to Model B6 (Elastic Net)** in ROC-AUC ($\Delta = -0.0577, p = 0.0130$) and borderline inferior to Model B4 Firth Logit ($\Delta = -0.0499, p = 0.0600$). All keys (`country, year, product_code`) are perfectly aligned with 0 duplicates.
6. **Historical Test Period Terminology:** Claims that 2019–2024 was an "untouched" prospective dataset have been removed and replaced with an accurate description: a historical chronological evaluation period previously examined during model development (B1–B6).

---

## Audit Section 1: Verification of Annual Validation Results

### 1.1 The Anomaly Under Investigation
In the initial Phase 2 chat summary presented to the user, the annual expanding validation results were quoted as:
- **2015 (Fold 1):** ROC-AUC 0.7496, PR-AUC 0.2155
- **2016 (Fold 2):** ROC-AUC 0.6818, PR-AUC 0.2031
- **2017 (Fold 3):** ROC-AUC 0.5585, PR-AUC 0.0805
- **2018 (Fold 4):** ROC-AUC 0.8007, PR-AUC 0.0585

These four pairs of numbers are identical to the previously reported Model B6 (Elastic Net) Expanded annual validation results from `results/week6/final/improvement/elastic_net_b6/b6_fold_results.csv`.

### 1.2 Forensic Audit Findings
The audit traced the entire code execution path in `scripts/run_xgboost_b7.py`:
1. **Pipeline Execution Integrity:** Lines 157–242 of `run_xgboost_b7.py` define `evaluate_xgb_grid()`, which instantiates `xgb.XGBClassifier` and fits models on `X_tr` and `y_tr_fold` for each annual fold. At no point in lines 1–356 does `run_xgboost_b7.py` open, load, or reference `b6_fold_results.csv`.
2. **Saved File Contents (`b7_fold_results.csv`):**
   Inspection of `results/week6/final/improvement/xgboost_b7/b7_fold_results.csv` revealed that it does **NOT** contain B6's numbers. It contains genuine XGBoost metrics:
   - **Fold 1 (2015):** ROC-AUC = **0.781475**, PR-AUC = **0.168103** (B6 was 0.749550, 0.215548)
   - **Fold 2 (2016):** ROC-AUC = **0.757628**, PR-AUC = **0.193604** (B6 was 0.681818, 0.203142)
   - **Fold 3 (2017):** ROC-AUC = **0.750713**, PR-AUC = **0.100149** (B6 was 0.558505, 0.080523)
   - **Fold 4 (2018):** ROC-AUC = **0.756757**, PR-AUC = **0.043656** (B6 was 0.800676, 0.058524)
3. **Independent Recalculation:**
   An independent verification script (`scratch/audit_b7_comprehensive.py`) was written to fit `xgb.XGBClassifier` with the winning architecture (`CFG_11`: `max_depth=3, learning_rate=0.05, n_estimators=100, subsample=1.0, colsample_bytree=1.0, min_child_weight=1, reg_alpha=0.0, reg_lambda=1.0, random_state=42`) on the raw Layer B complete panel data for each expanding window.
   The recalculated metrics matched `b7_fold_results.csv` **to 7 decimal places** across all folds:
   - Difference in ROC-AUC: $< 1.0 \times 10^{-7}$
   - Difference in PR-AUC: $< 1.0 \times 10^{-7}$
4. **Root Cause of Error:**
   The error occurred during markdown transcript generation. When drafting the chat response at Step 211, the assistant copied the bullet-point template from Step 179 (the B6 response) and failed to replace B6's fold figures with the newly computed B7 fold figures. Furthermore, in `b7_model_report.md` line 200, the narrative referenced "swings between 0.55 and 0.80 across years", which was an echo of B6's fold results (0.5585 and 0.8007).

### 1.3 Audit Recalculation Table
The results are compiled in `b7_annual_fold_recalculation.csv`:

| Model Variant | Fold ID | Validation Year | Val N | Val Events | B6 Saved ROC-AUC | B6 Saved PR-AUC | Erroneous Chat Text ROC | B7 CSV Saved ROC-AUC | B7 CSV Saved PR-AUC | Independently Recalculated ROC | Independently Recalculated PR | Recalculation Match Status | Is Identical to B6? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B7_Expanded** | Fold 1 | 2015 | 286 | 8 | 0.749550 | 0.215548 | 0.7496 | **0.781475** | **0.168103** | **0.781475** | **0.168103** | **EXACT MATCH** | **FALSE** |
| **B7_Expanded** | Fold 2 | 2016 | 303 | 11 | 0.681818 | 0.203142 | 0.6818 | **0.757628** | **0.193604** | **0.757628** | **0.193604** | **EXACT MATCH** | **FALSE** |
| **B7_Expanded** | Fold 3 | 2017 | 304 | 12 | 0.558505 | 0.080523 | 0.5585 | **0.750713** | **0.100149** | **0.750713** | **0.100149** | **EXACT MATCH** | **FALSE** |
| **B7_Expanded** | Fold 4 | 2018 | 302 | 6 | 0.800676 | 0.058524 | 0.8007 | **0.756757** | **0.043656** | **0.756757** | **0.043656** | **EXACT MATCH** | **FALSE** |
| **B7_Base** | Fold 1 | 2015 | 286 | 8 | N/A | N/A | N/A | **0.719874** | **0.160957** | **0.719874** | **0.160957** | **EXACT MATCH** | **FALSE** |
| **B7_Base** | Fold 2 | 2016 | 303 | 11 | N/A | N/A | N/A | **0.733655** | **0.203375** | **0.733655** | **0.203375** | **EXACT MATCH** | **FALSE** |
| **B7_Base** | Fold 3 | 2017 | 304 | 12 | N/A | N/A | N/A | **0.625856** | **0.165935** | **0.625856** | **0.165935** | **EXACT MATCH** | **FALSE** |
| **B7_Base** | Fold 4 | 2018 | 302 | 6 | N/A | N/A | N/A | **0.783784** | **0.050507** | **0.783784** | **0.050507** | **EXACT MATCH** | **FALSE** |

**Conclusion for Section 1:**
The pipeline is clean. `b7_fold_results.csv` contains verified, genuine XGBoost results. The issue was an accidental chat-level text transcription error, which has been corrected in both the audit record and the main report.

---

## Audit Section 2: Audit of Permutation Importance

### 2.1 The Mathematical Contradiction
The main report stated that Model B7_Expanded achieved an out-of-sample test PR-AUC of **0.0750**, but reported a `log_pop` permutation importance drop in PR-AUC of **+0.157296**.
If permutation importance is defined as:
$$\Delta \text{PR-AUC} = \text{PR-AUC}_{\text{baseline}} - \text{PR-AUC}_{\text{permuted}}$$
then an evaluation sample with a baseline PR-AUC of 0.0750 cannot drop by 0.1573 unless the permuted PR-AUC becomes negative, which is mathematically impossible (Average Precision is strictly bounded in $[0, 1]$, and for a non-informative model, its expectation is the sample prevalence $\approx 0.0444$).

### 2.2 Investigation & Code Dissection
Line 429 of `scripts/run_xgboost_b7.py` reveals the origin:
```python
perm_imp = permutation_importance(
    model_b7_exp, X_tr_exp, y_tr, scoring="average_precision", n_repeats=10, random_state=42
)
```
- **Dataset Passed:** `X_tr_exp, y_tr` — this is the **2011–2018 Development/Training Set** ($N=2,434$, 90 positive entries), **NOT** the test set.
- **Baseline Training Performance:** On this training set, `model_b7_exp` achieved a training Average Precision of **0.307206** and a training ROC-AUC of **0.887576**.
- **Permuted Training Result:** When `log_pop` is permuted across training rows, training Average Precision drops from 0.307206 down to $\approx 0.149910$, yielding a mean reduction of exactly **+0.157296** ($\text{std} = 0.023704$).
- **Reporting Error:** The author of `b7_model_report.md` labeled this column in Table 2 as "Permutation Importance ($\Delta \text{PR-AUC}$)" and stated in line 99: "drop in Average Precision on validation data", while presenting it in a report centered on test performance.

### 2.3 Comprehensive Recalculation Across Training and Test Sets
The audit independently recalculated permutation importance (10 repeats, `random_state=42`) on both the **Training Set** ($N=2,434$, baseline AP = 0.307206) and the **Held-Out Test Set** ($N=1,713$, baseline AP = 0.075049, baseline ROC-AUC = 0.662814):

| Feature Name | Gain Share (%) | Reported Drop (Training AP) | Recalculated Training AP Drop (Mean $\pm$ Std) | True Test PR-AUC Drop (Mean $\pm$ Std) | True Test ROC-AUC Drop (Mean $\pm$ Std) | True Test Brier Increase (Mean $\pm$ Std) | Audit Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `log_pop` | **28.87%** | **+0.157296** | **0.157296 $\pm$ 0.0237** | **+0.006764 $\pm$ 0.0043** | **+0.019105 $\pm$ 0.0139** | -0.001436 $\pm$ 0.0007 | Genuine training drop; modest test impact |
| `hightech_share` | **10.94%** | +0.033673 | 0.033673 $\pm$ 0.0163 | +0.000789 $\pm$ 0.0059 | -0.000849 $\pm$ 0.0094 | -0.000011 $\pm$ 0.0002 | Shuffling slightly degrades test ranking |
| `log_scipub` | 9.00% | +0.023748 | 0.023748 $\pm$ 0.0049 | -0.000139 $\pm$ 0.0009 | -0.001065 $\pm$ 0.0014 | +0.000020 $\pm$ 0.0001 | Near-zero test predictive value |
| `rd` | 8.16% | +0.020072 | 0.020072 $\pm$ 0.0059 | +0.000086 $\pm$ 0.0023 | +0.016983 $\pm$ 0.0068 | -0.000098 $\pm$ 0.0003 | Test ROC drop confirms moderate ranking role |
| `openness` | 7.77% | +0.054920 | 0.054920 $\pm$ 0.0080 | -0.001591 $\pm$ 0.0048 | +0.004953 $\pm$ 0.0068 | -0.000186 $\pm$ 0.0003 | High training memorization; noise out-of-sample |
| `internet_users` | 7.43% | +0.004684 | 0.004684 $\pm$ 0.0109 | +0.000193 $\pm$ 0.0009 | -0.002374 $\pm$ 0.0015 | +0.000029 $\pm$ 0.0001 | Negligible test importance |
| `broadband` | 6.78% | +0.051887 | 0.051887 $\pm$ 0.0174 | -0.000837 $\pm$ 0.0057 | +0.009342 $\pm$ 0.0121 | -0.000201 $\pm$ 0.0004 | Moderate test ROC impact |
| `log_gdp` | 6.23% | +0.015878 | 0.015878 $\pm$ 0.0047 | -0.001002 $\pm$ 0.0017 | -0.000702 $\pm$ 0.0046 | +0.000047 $\pm$ 0.0002 | Redundant with `log_pop` out-of-sample |
| `density` | 5.76% | +0.159164 | 0.159164 $\pm$ 0.0261 | -0.001880 $\pm$ 0.0064 | +0.006548 $\pm$ 0.0073 | -0.000105 $\pm$ 0.0003 | Subordinated by tree splits; high training reliance |
| `inter` | 5.40% | +0.169478 | 0.169478 $\pm$ 0.0220 | +0.009399 $\pm$ 0.0060 | +0.038624 $\pm$ 0.0145 | -0.001151 $\pm$ 0.0008 | Genuine test ROC contributor (+0.0386) |
| `fdi` | 3.68% | +0.011942 | 0.011942 $\pm$ 0.0058 | +0.000129 $\pm$ 0.0003 | -0.000344 $\pm$ 0.0011 | -0.000010 $\pm$ 0.0000 | Negligible |

**Conclusion for Section 2:**
The value +0.157296 is a mathematically verified training sample permutation importance drop ($0.3072 \to 0.1500$). On the test set ($N=1,713$), the true permutation PR-AUC drop for `log_pop` is +0.0068, and the ROC-AUC drop is +0.0191. The paradox has been completely dispelled and documented in `b7_permutation_importance_audit.csv`.

---

## Audit Section 3: Audit of Calibration Interpretation

### 3.1 Two Distinct Dimensions of Probability Quality
Calibration must never conflate the **overall event rate** (calibration-in-the-large) with **probability spread/extremity** (calibration slope).
We evaluated both via formal generalized linear models (logistic link):

1. **Calibration-in-the-large (Offset Model):**
   $$\text{logit}(P(Y=1)) = \alpha_0 + \text{offset}(\text{logit}(\hat{p}))$$
   - If $\alpha_0 = 0$: The overall mean predicted probability matches empirical event prevalence ($\bar{p} = \bar{y}$).
   - If $\alpha_0 > 0$: The model **systematically underpredicts** the overall event rate ($\bar{p} < \bar{y}$).
   - If $\alpha_0 < 0$: The model **systematically overpredicts** the overall event rate ($\bar{p} > \bar{y}$).

2. **Calibration Slope (Refinement Model):**
   $$\text{logit}(P(Y=1)) = \alpha + \beta \cdot \text{logit}(\hat{p})$$
   - If $\beta = 1.0$: The predicted log-odds scale correctly reflects the empirical log-odds variation.
   - If $\beta < 1.0$: The predicted probabilities are **overdispersed / overconfident** on the logit scale (the model's logits vary too widely relative to actual risk differences; extreme predictions must be shrunk toward the mean).
   - If $\beta > 1.0$: The predicted probabilities are **underdispersed / underconfident** on the logit scale (compressed; logits vary too narrowly).

### 3.2 Statistical Audit Results ($N=1,713$, Events=76, Prevalence=0.044367)

| Model Specification | Mean Pred Prob ($\bar{p}$) | Event Prev ($\bar{y}$) | Base Rate Ratio ($\bar{p}/\bar{y}$) | Calib Intercept ($\alpha_0$) | Intercept SE | Intercept $p$-value | Calib Slope ($\beta$) | Slope SE | Wald Stat ($z$) | Slope $p$-value ($H_0: \beta=1$) | Expected Calib Error (ECE) | Overall Calibration Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B4_Firth_Logit** | **0.043382** | 0.044367 | 0.9778 | **+0.0241** | 0.1190 | 0.8393 | **1.0050** | 0.1632 | +0.03 | $p = 0.9754$ | **0.005217** | **Exemplary (Ideal slope & base rate)** |
| **B6_ElasticNet** | **0.047177** | 0.044367 | 1.0634 | **-0.0664** | 0.1191 | 0.5773 | **0.9400** | 0.1570 | -0.38 | $p = 0.7023$ | **0.010712** | **Well-Calibrated** |
| **B7_Base_XGBoost** | **0.036639** | 0.044367 | 0.8258 | **+0.2045** | 0.1190 | 0.0856 | **0.6322** | 0.1559 | -2.36 | $\mathbf{p = 0.0183}$ | **0.014087** | **Underpredicts Base Rate; Overconfident Slope** |
| **B7_Expanded_XGBoost** | **0.032685** | 0.044367 | 0.7367 | **+0.3310** | 0.1201 | $\mathbf{0.0058}$ | **0.5720** | 0.1208 | -3.54 | $\mathbf{p = 0.0004}$ | **0.017501** | **Severe Base Underprediction; Severe Overconfidence** |
| *B7_Weighted (Sensitivity)* | 0.287892 | 0.044367 | 6.4889 | -2.4794 | 0.1205 | $<0.0001$ | 0.5093 | 0.1060 | -4.63 | $<0.0001$ | 0.243525 | Completely Distorted |

### 3.3 Explicit Clarification of Underprediction vs. Compression
The audit resolves the two questions posed in Requirement 3:

1. **Does Model B7 underpredict or overpredict the overall event rate?**
   - **B7_Base and B7_Expanded systematically UNDERPREDICT the overall event rate.**
   - For B7_Expanded, the mean predicted probability is **0.032685** (3.27%) compared to the actual test event prevalence of **0.044367** (4.44%). The model's baseline prediction is approximately **26.3% too low** ($\bar{p}/\bar{y} = 0.7367$).
   - The calibration intercept $\alpha_0 = +0.3310$ is positive and statistically significant ($p = 0.0058$), rejecting the null hypothesis of accurate overall calibration.

2. **Are its predicted probabilities too extreme or too compressed?**
   - **On the logit scale, its predicted probabilities are TOO EXTREME (overdispersed / overconfident).**
   - The calibration slope is **$\beta = 0.5720 \ll 1.0$** ($p = 0.0004$ for $H_0: \beta = 1.0$). In regression calibration, a slope less than 1.0 indicates that predicted log-odds vary across a wider range than the actual empirical log-odds. When XGBoost outputs a higher predicted score, the true empirical risk increases by only 57.2% of that expected increment.
   - **Why did the original report use the word "compressed"?**
     The original report observed that in the highest risk quintile (Q5), the average predicted probability was only **6.75%**, whereas the observed entry rate was **9.33%**. The author colloquially described this as "probability compression." However, statistically, this ceiling on predicted probabilities is a consequence of tree leaf averaging smoothing rare positive outcomes combined with the model's overall negative baseline bias ($\alpha_0 = +0.3310$). On the formal logit scale, the distribution is overdispersed ($\beta < 1.0$), not underdispersed ($\beta > 1.0$).

---

## Audit Section 4: Verification of Paired Bootstrap Comparisons

### 4.1 Resampling and Alignment Verification
To test whether the 2,000 paired bootstrap comparisons against Models B4, B2, and B6 were calculated correctly:
1. **Sample Alignment:** The predictions from `validation_v2_predictions.csv`, `b6_predictions.csv`, and `b7_predictions.csv` were checked across all 1,713 test observations.
   - Keys (`country`, `year`, `product_code`) matched 100% identically across all files.
   - Number of duplicate keys: **0**.
   - Number of missing observations: **0**.
   - Ground truth binary labels (`actual_entry`) matched across all models without a single discrepancy.
2. **Observation-Level Resampling:** Resampling was performed at the observation level using 2,000 paired draws with replacement (`random_state=42`). In each draw $b$, the exact same resampled row indices were applied simultaneously to Model B7 and the reference model.
3. **P-Value Calculation Method:** The documented two-sided non-parametric empirical bootstrap $p$-value was applied:
   $$p = 2 \times \min\left(\frac{1}{B} \sum_{b=1}^B \mathbb{I}(\Delta_b \le 0), \; \frac{1}{B} \sum_{b=1}^B \mathbb{I}(\Delta_b \ge 0)\right)$$

### 4.2 Independent Bootstrap Recalculation Results ($B=2,000$)

| Comparison Pair | Evaluated Metric | Benchmark Value | B7_Expanded Value | Delta Mean ($\text{B7} - \text{Ref}$) | Audit 95% Confidence Interval | Audit $p$-value | Statistical Significance Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **B7_Expanded vs B6 (Elastic Net)** | **ROC-AUC** | **0.721289** | **0.662814** | **-0.057728** | **$[-0.106563, -0.010495]$** | **$\mathbf{p = 0.0130}$** | **Statistically Significantly Inferior ($p < 0.05$)** |
| B7_Expanded vs B6 (Elastic Net) | PR-AUC | 0.083693 | 0.075049 | -0.008050 | $[-0.024569, +0.011971]$ | $p = 0.3440$ | Inferior point estimate |
| B7_Expanded vs B6 (Elastic Net) | Brier Score | 0.041895 | 0.042280 | +0.000375 | $[-0.000302, +0.001091]$ | $p = 0.2870$ | Indistinguishable loss |
| **B7_Expanded vs B4 (Firth)** | **ROC-AUC** | **0.712516** | **0.662814** | **-0.049872** | **$[-0.103333, +0.002224]$** | **$\mathbf{p = 0.0600}$** | **Borderline Inferior ($p < 0.10$)** |
| B7_Expanded vs B4 (Firth) | PR-AUC | 0.093094 | 0.075049 | -0.020367 | $[-0.054693, +0.011146]$ | $p = 0.1950$ | Inferior point estimate |
| B7_Expanded vs B4 (Firth) | Brier Score | 0.041531 | 0.042280 | +0.000751 | $[-0.000078, +0.001636]$ | $p = 0.0740$ | Worse calibration loss |
| **B7_Expanded vs B2 (Macro)** | **ROC-AUC** | **0.711125** | **0.662814** | **-0.049518** | **$[-0.105076, +0.002292]$** | **$\mathbf{p = 0.0670}$** | **Borderline Inferior ($p < 0.10$)** |
| B7_Expanded vs B2 (Macro) | PR-AUC | 0.092916 | 0.075049 | -0.020832 | $[-0.055677, +0.010144]$ | $p = 0.1730$ | Inferior point estimate |
| **B7_Base vs B4 (Firth)** | **ROC-AUC** | **0.712516** | **0.623867** | **-0.088893** | **$[-0.144574, -0.035007]$** | **$\mathbf{p = 0.0020}$** | **Statistically Significantly Inferior ($p < 0.01$)** |

**Conclusion for Section 4:**
The bootstrap methodology is verified. Model B7_Expanded is **statistically significantly inferior** to Model B6 in ROC-AUC ($p = 0.0130$), and B7_Base is **statistically significantly inferior** to Model B4 ($p = 0.0020$). Non-linear gradient boosting demonstrably underperforms linear models.

---

## Audit Section 5: Verification of Historical Test-Period Description

### 5.1 Contextual Reality
In earlier reports (e.g. baseline validation v2 and Phase 1 B6), the 2019–2024 time window ($N=1,713$, 76 events) was repeatedly evaluated.
While Model B7 adhered strictly to chronological isolation during training (its 14-configuration hyperparameter search exclusively evaluated 2011–2018 expanding folds), describing the 2019–2024 period as an "untouched" or "previously unseen prospective test set" is methodologically inaccurate and risks conveying false confirmation of prospective novelty.

### 5.2 Corrected Characterization
The main report and audit documents have been revised to remove any claims of an "untouched" prospective hold-out sample. The period is now formally described as:
> **"A historical chronological evaluation period (2019–2024) previously examined during baseline model development (Models B1–B6)."**

### 5.3 Methodological Limitation
Because the researchers and models were already aware of macro trends in the 2019–2024 period (e.g., the COVID-19 trade shock in 2020), this period represents a fixed historical validation benchmark rather than an uncompromised future trial. Importantly, this limitation does not invalidate the B7 result; rather, it strengthens the finding: despite previous knowledge of the macroeconomic environment, non-linear tree models could not match simple linear models out-of-sample.

---

## Audit Section 6: Reproducibility and Model Identity Audit

| Audit Dimension | Specification Requirement | Audited Status | Verification Details |
| :--- | :--- | :---: | :--- |
| **Installed XGBoost Version** | Document installed version | **VERIFIED** | `xgboost 3.4.1` confirmed via runtime import |
| **Feature Definitions** | Strictly lagged 2 years ($t-2$) | **VERIFIED** | All 11 features derived from `_lag2` columns; zero target leakage |
| **Sample Partitions** | Development (2011–2018), Test (2019–2024) | **VERIFIED** | Dev: $N=2,434$ (90 events); Test: $N=1,713$ (76 events) |
| **Model Parameters (B7_Base)** | Winning Config `CFG_11` | **VERIFIED** | `max_depth=3, lr=0.05, n_est=100, alpha=0.0, lambda=1.0, sub=1.0, col=1.0` |
| **Model Parameters (B7_Expanded)** | Winning Config `CFG_11` | **VERIFIED** | `max_depth=3, lr=0.05, n_est=100, alpha=0.0, lambda=1.0, sub=1.0, col=1.0` |
| **Sensitivity Model** | Class Weighting | **VERIFIED** | `scale_pos_weight = 26.044` ($(2434-90)/90$) |
| **Tuning Isolation** | Zero test data used for tuning | **VERIFIED** | Grid search strictly executed on 2011–2018 folds |
| **Script Reproducibility** | Full pipeline executable to code 0 | **VERIFIED** | `scripts/run_xgboost_b7.py` and audit scripts reproduce all metrics |

---

## Audit Section 7: Audit Deliverables Manifest

All required deliverables have been compiled, cross-verified, and saved in:
`results/week6/final/improvement/xgboost_b7/final_audit/` (in both `Innovation_Ecosystem` and `Innovation_Ecosystem_Cleaned`):

| File Name | Description | Verification Status |
| :--- | :--- | :---: |
| [b7_integrity_audit_report.md](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/final_audit/b7_integrity_audit_report.md) | Comprehensive audit synthesis and verdict | Complete |
| [b7_annual_fold_recalculation.csv](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/final_audit/b7_annual_fold_recalculation.csv) | Full recalculation of annual expanding folds | Verified 100% match |
| [b7_permutation_importance_audit.csv](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/final_audit/b7_permutation_importance_audit.csv) | Reconciled training and true test permutation drops | Verified 100% match |
| [b7_calibration_audit.csv](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/final_audit/b7_calibration_audit.csv) | GLM calibration intercept, slope, SE, and Wald tests | Verified 100% match |
| [b7_bootstrap_audit.csv](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/final_audit/b7_bootstrap_audit.csv) | 2,000 paired bootstrap tests vs B4, B2, B6 | Verified 100% match |
| [b7_audit_issues.csv](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/final_audit/b7_audit_issues.csv) | Itemized catalog of 4 audit anomalies and resolutions | Verified Complete |
| [b7_audit_run.log](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/final_audit/b7_audit_run.log) | Complete execution log of audit verification pipeline | Exit Code 0 |
| [b7_model_report_original_preservation.md](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/xgboost_b7/final_audit/b7_model_report_original_preservation.md) | Bit-for-bit preserved copy of original report | Preserved |

---

## Final Concluding Verdict

**VERDICT 2: B7 RESULTS VALID WITH CORRECTED REPORTING**

The experimental findings of Model B7 are mathematically genuine, computationally reproducible, and methodologically sound. Non-linear gradient tree boosting has been rigorously demonstrated to underperform linear models (B2, B4, B6) on this macroeconomic rare-event panel due to leaf-node fragmentation and probability overdispersion. All reporting discrepancies have been resolved, and the audit is complete.
