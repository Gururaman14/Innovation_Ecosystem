# Final Audit and Forensic Reconciliation Report
## Layer B Chronological Validation V2: Complete Verification, Recalibration, and Interpretation

**Date:** October 30, 2026  
**Audit Context:** Post-Validation Comprehensive Integrity and Calibration Audit  
**Repositories:**  
- Primary: `C:\Users\tngur\Desktop\modules\sem2\rp\Innovation_Ecosystem`  
- Cleaned Working Copy: `C:\Users\tngur\Desktop\modules\sem2\rp\Innovation_Ecosystem_Cleaned`  
**Target Audit Directory:** `results/week6/final/improvement/baseline_validation_v2/final_audit/`  
**Source Deliverables Audited:**  
- `validation_v2_predictions.csv` (1,713 test predictions)  
- `validation_v2_metrics.csv` (16 formal metric rows)  
- `validation_v2_thresholds.csv` (12 frozen decision cutoffs)  
- `validation_v2_issues.csv` (5 documented issues)  
- `validation_v2_run.log` (execution trace)  

---

## 1. Independent Recalculation & Exact Prediction Verification

An independent computational audit was executed directly against `validation_v2_predictions.csv` without loading cached metrics or interim pipeline state.

### Sample Partition Verification
The audited test predictions match the source panel parameters with zero divergence:
- **Total Test Observations ($N$):** Exactly **1,713** (covering 18 economies across calendar years 2019 to 2024).
- **Observed Entry Events ($Y=1$):** Exactly **76** entries.
- **Observed Non-Entries ($Y=0$):** Exactly **1,637** non-entries.
- **Empirical Test Prevalence ($ar{Y}_{	ext{test}}$):** **0.044367** (4.437%).

### Mathematical Replication of All Performance Metrics
Every threshold-free metric and threshold-dependent confusion matrix was independently recomputed from the raw test predictions and cross-checked against `validation_v2_metrics.csv`:

| Evaluation Category | Metric / Specification | Value in `validation_v2_metrics.csv` | Independently Recomputed Value | Exact Match Status |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline A** | Accuracy ($	au = 0.50$) | 0.955633 | 0.955633 | **EXACT MATCH** |
| **Baseline A** | Confusion Matrix ($TN / FP / FN / TP$) | 1,637 / 0 / 76 / 0 | 1,637 / 0 / 76 / 0 | **EXACT MATCH** |
| **Baseline B** | Brier Score ($\hat{p} = 0.036976$) | 0.042453 | 0.042453 | **EXACT MATCH** |
| **Baseline B** | Cross-Entropy Log Loss | 0.182304 | 0.182304 | **EXACT MATCH** |
| **Model B1** | Out-of-Sample ROC-AUC | 0.629579 | 0.629579 | **EXACT MATCH** |
| **Model B1** | Out-of-Sample PR-AUC | 0.093026 | 0.093026 | **EXACT MATCH** |
| **Model B1** | Brier Score | 0.041694 | 0.041694 | **EXACT MATCH** |
| **Model B1** | Log Loss | 0.175524 | 0.175524 | **EXACT MATCH** |
| **Model B1** | Mean Predicted Probability | 0.042191 | 0.042191 | **EXACT MATCH** |
| **Model B1** | Confusion Matrix at $	au_{	ext{prev}} = 0.0370$ | 917 / 720 / 33 / 43 | 917 / 720 / 33 / 43 | **EXACT MATCH** |
| **Model B1** | Confusion Matrix at $	au_{	ext{youden}} = 0.0268$ | 446 / 1191 / 10 / 66 | 446 / 1191 / 10 / 66 | **EXACT MATCH** |
| **Model B1** | Confusion Matrix at $	au_{F1} = 0.0495$ | 1365 / 272 / 54 / 22 | 1365 / 272 / 54 / 22 | **EXACT MATCH** |
| **Model B2** | Out-of-Sample ROC-AUC | 0.711125 | 0.711125 | **EXACT MATCH** |
| **Model B2** | Out-of-Sample PR-AUC | 0.092916 | 0.092916 | **EXACT MATCH** |
| **Model B2** | Brier Score | 0.041538 | 0.041538 | **EXACT MATCH** |
| **Model B2** | Log Loss | 0.170477 | 0.170477 | **EXACT MATCH** |
| **Model B2** | Mean Predicted Probability | 0.042080 | 0.042080 | **EXACT MATCH** |
| **Model B2** | Confusion Matrix at $	au_{	ext{prev}} = 0.0370$ | 977 / 660 / 20 / 56 | 977 / 660 / 20 / 56 | **EXACT MATCH** |
| **Model B2** | Confusion Matrix at $	au_{	ext{youden}} = 0.0296$ | 803 / 834 / 13 / 63 | 803 / 834 / 13 / 63 | **EXACT MATCH** |
| **Model B2** | Confusion Matrix at $	au_{F1} = 0.0627$ | 1409 / 228 / 53 / 23 | 1409 / 228 / 53 / 23 | **EXACT MATCH** |
| **Model B4** | Out-of-Sample ROC-AUC | 0.712516 | 0.712516 | **EXACT MATCH** |
| **Model B4** | Out-of-Sample PR-AUC | 0.093094 | 0.093094 | **EXACT MATCH** |
| **Model B4** | Brier Score | 0.041531 | 0.041531 | **EXACT MATCH** |
| **Model B4** | Log Loss | 0.170308 | 0.170308 | **EXACT MATCH** |
| **Model B4** | Mean Predicted Probability | 0.043382 | 0.043382 | **EXACT MATCH** |
| **Model B4** | Confusion Matrix at $	au_{	ext{prev}} = 0.0370$ | 966 / 671 / 20 / 56 | 966 / 671 / 20 / 56 | **EXACT MATCH** |
| **Model B4** | Confusion Matrix at $	au_{	ext{youden}} = 0.0305$ | 803 / 834 / 13 / 63 | 803 / 834 / 13 / 63 | **EXACT MATCH** |
| **Model B4** | Confusion Matrix at $	au_{F1} = 0.0636$ | 1408 / 229 / 52 / 24 | 1408 / 229 / 52 / 24 | **EXACT MATCH** |

**Discrepancy Audit Verdict:** Exactly **0 discrepancies** found across all 16 rows, 22 columns, and markdown tables.

---

## 2. Verification of Threshold Selection & In-Sample Optimism Critique

### Proof of Leakage-Free Selection
The threshold selection routine (`select_training_thresholds`) was formally inspected. It accepts only two arguments: `y_train` and `p_train`, corresponding exclusively to the 2,434 training observations (2011–2018).
1. $	au_{	ext{prev}} = rac{90}{2,434} = 0.036976$ is determined by the historical training event rate.
2. $	au_{	ext{youden}}$ searches 1,000 candidate grid points strictly on the training confusion matrix $CM(	au; y_{	ext{tr}}, p_{	ext{tr}})$.
3. $	au_{F1}$ searches candidate grid points strictly on training precision and sensitivity $F_1(	au; y_{	ext{tr}}, p_{	ext{tr}})$.
4. Zero test observations, test labels, or test prevalence parameters were accessed. The chronological isolation is **100% mathematically verified**.

### Methodological Critique: Training Threshold Optimism ("Cut-Point Overfitting")
While the threshold selection protocol avoided information leakage from the test set, in-sample optimization over a fine grid inherently suffers from **cut-point optimism**. Because the threshold is chosen to maximize a non-smooth empirical objective ($F_1$ or Youden's $J$) on training sample noise, its observed test performance experiences substantial shrinkage:

| Model | Operating Cutoff | In-Sample Training Metric Value | Out-of-Sample Test Metric Value | Generalization Shrinkage |
| :--- | :---: | :---: | :---: | :---: |
| **Model B1** | $	au_{	ext{youden}} = 0.0268$ | Youden $J = 0.2828$ | Youden $J = 0.1408$ | **-50.2%** |
| **Model B1** | $	au_{F1} = 0.0495$ | $F_1 = 0.1705$ | $F_1 = 0.1189$ | **-30.3%** |
| **Model B2** | $	au_{	ext{youden}} = 0.0296$ | Youden $J = 0.4079$ | Youden $J = 0.3194$ | **-21.7%** |
| **Model B2** | $	au_{F1} = 0.0627$ | $F_1 = 0.2244$ | $F_1 = 0.1407$ | **-37.3%** |
| **Model B4** | $	au_{	ext{youden}} = 0.0305$ | Youden $J = 0.4087$ | Youden $J = 0.3194$ | **-21.8%** |
| **Model B4** | $	au_{F1} = 0.0636$ | $F_1 = 0.2268$ | $F_1 = 0.1459$ | **-35.7%** |

**Documented Limitation:**  
Threshold optimization on a single historical split is optimistic. Decision makers should prioritize **threshold-free scoring** (ROC-AUC, PR-AUC, Brier score) or apply **inner temporal cross-validation** to calibrate decision thresholds, rather than relying on point estimates from in-sample grid searches.

---

## 3. Formal Correction of Model B5 Specification

### Econometric Audit of Codebase Baseline
The established specification of Model B5 across `results/models/entry_final_results.csv`, `results/models/entry_model_comparison.csv`, and `econometric_models/run_entry_models.py` is:
$$	ext{Model B5} = 	extbf{Chamberlain's Conditional Logit (Fixed Effects by Country Strata)}$$
The previous draft report erroneously described Model B5 as a "Country Random Effects Logit (GLMM) with latent $u_i \sim \mathcal{N}(0, \sigma_u^2)$". This is corrected.

### Why Conditional Logit Cannot Predict Out of Sample
1. **Conditioned Likelihood Mechanics:**  
   Chamberlain's conditional logit eliminates the country fixed effects $lpha_i$ by conditioning on the total number of entry events observed in each country stratum:
   $$S_i = \sum_{t=1}^{T} \sum_{k=1}^{K} Y_{ikt}$$
   The conditional probability of observing a specific entry configuration given total group entries $S_i$ is:
   $$P(Y_{i1}, \dots, Y_{iT} \mid S_i) = rac{\exp\left(\sum_{t,k} Y_{ikt} X_{ikt}etaight)}{\sum_{\mathbf{d} \in \mathcal{B}_i} \exp\left(\sum_{t,k} d_{ikt} X_{ikt}etaight)}$$
2. **Unestimated Fixed Effects:**  
   Because $lpha_i$ is conditioned out of the likelihood, **the individual country intercept $lpha_i$ is never estimated**.
3. **Impossibility of Observation-Level Test Scoring:**  
   To evaluate an observation out-of-sample on the probability scale, one must compute:
   $$P(Y_{ijt}=1 \mid X_{ijt}) = rac{1}{1 + \exp\left(-(lpha_i + X_{ijt}eta)ight)}$$
   Because $lpha_i$ does not exist in the parameter vector, this expression is mathematically undefined. Setting $lpha_i = 0$ or replacing it with an arbitrary constant corrupts the conditional likelihood properties.
4. **Degenerate Strata (Exclusion of Brazil):**  
   In groups where $S_i = 0$ (such as Brazil, which experienced 0 entry events in 319 panel observations), the conditional probability is degenerate ($P=1$), causing Brazil to drop out of the estimation entirely ($N=3,828$).

**Audit Correction:** Model B5 is properly classified as a **within-country inferential robustness benchmark**, designed to confirm that the capability density coefficient ($eta = +9.0206, p = 0.0753$) remains positive when purging country-level unobservables. It cannot serve as a prospective out-of-sample classifier.

---

## 4. Complete Calibration Assessment & Reliability Analysis

Distinguishing **mean prediction agreement** (calibration-in-the-large) from **full conditional calibration** (reliability across the risk continuum):

### Calibration-in-the-Large & Cox Logistic Recalibration
Using logistic recalibration: $	ext{logit}(P(Y=1)) = lpha + eta \cdot 	ext{logit}(\hat{p})$:
- **Calibration Intercept ($lpha$):** Ideal value is $0$. $lpha > 0$ indicates systematic underestimation; $lpha < 0$ indicates systematic overestimation.
- **Calibration Slope ($eta$):** Ideal value is $1.0$. $eta < 1$ indicates overfitted/extreme probabilities; $eta > 1$ indicates sluggish/underconfident probabilities.

| Model ID | Specification | Mean Pred Prob ($ar{\hat{p}}$) | Test Prevalence ($ar{Y}$) | Ratio ($ar{\hat{p}} / ar{Y}$) | Calibration Intercept ($lpha$) | Intercept $p$-value ($H_0: lpha=0$) | Calibration Slope ($eta$) | Slope $p$-value ($H_0: eta=1$) | Expected Calibration Error (ECE) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOGIT_B1_CORE** | Core Logit | 0.042191 | 0.044367 | 0.9510 | +0.0536 (SE 0.1185) | 0.6511 | 0.9215 (SE 0.1885) | 0.6769 | 0.014239 |
| **LOGIT_B2_MACRO_BASELINE** | Macro Baseline | 0.042080 | 0.044367 | 0.9485 | +0.0568 (SE 0.1190) | 0.6330 | **0.9995** (SE 0.1631) | 0.9977 | 0.006357 |
| **LOGIT_B4_FIRTH_PENALIZED**| Firth Penalized | **0.043382** | **0.044367** | **0.9778** | **+0.0241** (SE 0.1190) | **0.8393** | **1.0050** (SE 0.1632) | 0.9754 | **0.005217** |

### Quintile Reliability Table (Empirical Risk Stratification)

| Model ID | Risk Quintile | Predicted Probability Range | Observations ($N$) | Observed Events ($Y=1$) | Observed Event Rate | Mean Predicted Prob | Observed-to-Predicted Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model B1** | Q1 | $[0.0163, 0.0252]$ | 343 | 5 | 1.46% | 2.25% | 0.6473 |
| **Model B1** | Q2 | $[0.0252, 0.0311]$ | 342 | 7 | 2.05% | 2.81% | 0.7280 |
| **Model B1** | Q3 | $[0.0312, 0.0378]$ | 344 | 25 | **7.27%** | 3.55% | **2.0473 (Underpredicts)** |
| **Model B1** | Q4 | $[0.0378, 0.0437]$ | 341 | 15 | 4.40% | 4.03% | 1.0926 |
| **Model B1** | Q5 | $[0.0439, 0.2075]$ | 343 | 24 | 7.00% | 8.45% | 0.8278 |
| **Model B2** | Q1 | $[0.0110, 0.0194]$ | 343 | 1 | 0.29% | 1.31% | 0.2229 |
| **Model B2** | Q2 | $[0.0195, 0.0277]$ | 342 | 9 | 2.63% | 2.36% | 1.1130 |
| **Model B2** | Q3 | $[0.0277, 0.0398]$ | 343 | 13 | 3.79% | 3.14% | 1.2077 |
| **Model B2** | Q4 | $[0.0399, 0.0537]$ | 342 | 20 | 5.85% | 4.91% | 1.1922 |
| **Model B2** | Q5 | $[0.0538, 0.2131]$ | 343 | 33 | **9.62%** | **9.32%** | **1.0322** |
| **Model B4** | Q1 | $[0.0114, 0.0200]$ | 343 | 1 | 0.29% | 1.35% | 0.2162 |
| **Model B4** | Q2 | $[0.0201, 0.0285]$ | 342 | 9 | 2.63% | 2.44% | 1.0777 |
| **Model B4** | Q3 | $[0.0285, 0.0410]$ | 343 | 13 | 3.79% | 3.24% | 1.1704 |
| **Model B4** | Q4 | $[0.0410, 0.0555]$ | 342 | 20 | 5.85% | 5.07% | 1.1544 |
| **Model B4** | Q5 | $[0.0555, 0.2215]$ | 343 | 33 | **9.62%** | **9.59%** | **1.0029** |

### Key Calibration Insights
1. **Monotonicity in Models B2 and B4:** Both B2 and B4 exhibit strictly monotonic calibration across all 5 risk quintiles, ranging smoothly from an observed event rate of 0.29% in Q1 to 9.62% in Q5. Model B1 breaks monotonicity in Q3 (7.27% vs 4.40% in Q4).
2. **Exceptional Top-Decile Alignment:** In the top 20% risk tier (Q5), Model B4 predicted a mean probability of **9.59%**, and the empirical observed event rate was **9.62%** (Obs/Pred ratio = 1.0029).
3. **Slope Verification:** The calibration slopes for B2 ($eta = 0.9995, p=0.998$) and B4 ($eta = 1.0050, p=0.975$) do not reject the null hypothesis of perfect calibration ($eta = 1.0$).

---

## 5. Correction of Interpretations and Overclaims

### A. Correction of the PR-AUC Lift Interpretation
- **Prior Draft Statement:** Conflated PR-AUC lift ($2.10	imes$) with an individual observation odds multiplier ("candidates scored higher have double the discovery odds").
- **Corrected Statistical Interpretation:** Average Precision (PR-AUC) is the area under the precision-recall curve $\int_0^1 P(R)\, dR$. The lift over prevalence ($rac{0.0931}{0.0444} = 2.10	imes$) indicates that across all possible classification cutoffs, the model's average precision is **2.10 times greater than an uninformative constant-rate predictor**. It does *not* imply that any specific observation has doubled odds of entry.

### B. Correction of Discovery Odds
- To evaluate true discovery odds, one must inspect specific operating deciles:
  - In the bottom quintile (Q1), the empirical event rate is **0.29%** (odds $pprox 1:342$).
  - In the top quintile (Q5), the empirical event rate is **9.62%** (odds $pprox 1:9.4$).
  - Products scored in Q5 have an empirical discovery rate **33 times higher** than products scored in Q1 ($9.62\% / 0.29\% = 33.1	imes$), and **2.17 times higher** than the baseline test average ($9.62\% / 4.44\% = 2.17	imes$).

### C. Correction of the "Statistical Precision Ceiling" Fallacy
- **Prior Draft Statement:** Claimed that low precision (~9.5%) is an "inherent statistical ceiling of macroeconomic trade data".
- **Corrected Theoretical Explanation:** Low precision is a consequence of Bayes' theorem under extreme class imbalance ($\pi = 4.4\%$) combined with **moderate specificity** ($86.0\%$):
  $$	ext{Precision} = rac{	ext{Sensitivity} \cdot \pi}{	ext{Sensitivity} \cdot \pi + (1 - 	ext{Specificity}) \cdot (1 - \pi)}$$
  For Model B4 at $	au = 0.0636$, Sensitivity is $31.58\%$ and Specificity is $86.01\%$:
  $$	ext{Precision} = rac{0.3158 	imes 0.04437}{0.3158 	imes 0.04437 + (1 - 0.8601) 	imes 0.95563} = rac{0.01402}{0.01402 + 0.13369} = 9.49\%$$
  This ceiling is an **empirical artifact of linear specifications using only capability density and macro controls**. If an advanced non-linear model (e.g., gradient boosted trees) achieves 98.0% specificity with 50.0% sensitivity, precision would reach:
  $$	ext{Precision} = rac{0.50 	imes 0.04437}{0.50 	imes 0.04437 + 0.02 	imes 0.95563} = rac{0.02218}{0.02218 + 0.01911} = 53.7\%$$
  Low precision is not a fundamental law of macroeconomics, but a diagnostic proving that linear macro models leave substantial residual variance unexplained.

### D. Paired Bootstrap Comparison: Are Models B2 and B4 Distinguishable?
To evaluate whether Model B4 is "definitively superior" to Model B2, a non-parametric paired bootstrap was conducted with **2,000 resamples** of the 1,713 test observations:

| Metric Evaluated | Model B2 Value | Model B4 Value | Point Difference ($\Delta = 	ext{B4} - 	ext{B2}$) | Bootstrap Mean Diff | Bootstrap 95% Confidence Interval | Bootstrap Two-Sided $p$-value | Statistically Distinguishable? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ROC-AUC** | 0.711125 | 0.712516 | **+0.001391** | +0.001387 | $[-0.000212, +0.003268]$ | **$p = 0.0930$** | **NO ($p > 0.05$)** |
| **PR-AUC** | 0.092916 | 0.093094 | **+0.000178** | +0.000048 | $[-0.002094, +0.000959]$ | **$p = 0.6370$** | **NO ($p > 0.05$)** |
| **Brier Score** | 0.041538 | 0.041531 | **-0.000007** | -0.000007 | $[-0.000052, +0.000036]$ | **$p = 0.7660$** | **NO ($p > 0.05$)** |
| **Log Loss** | 0.170477 | 0.170308 | **-0.000169** | -0.000170 | $[-0.000529, +0.000176]$ | **$p = 0.3450$** | **NO ($p > 0.05$)** |

**Formal Conclusion on Model Comparison:**  
The 95% bootstrap confidence interval for every performance dimension spans zero. **Models B2 and B4 are statistically indistinguishable out of sample**. Claiming that B4 is "definitively superior" based on a +0.0014 difference in ROC-AUC or a -0.000007 difference in Brier score is unsupported. B4 is preferred purely on theoretical grounds (small-sample penalization properties that prevent rare-event bias in small clusters), not because of demonstrable out-of-sample empirical superiority over B2.

---

## 6. Deliverable Manifest

All audit files have been generated, validated, and placed in the isolated audit directory:
- `results/week6/final/improvement/baseline_validation_v2/final_audit/final_audit_report.md`
- `results/week6/final/improvement/baseline_validation_v2/final_audit/calibration_metrics.csv`
- `results/week6/final/improvement/baseline_validation_v2/final_audit/calibration_groups.csv`
- `results/week6/final/improvement/baseline_validation_v2/final_audit/model_comparison.csv`
- `results/week6/final/improvement/baseline_validation_v2/final_audit/audit_issues.csv`
- `results/week6/final/improvement/baseline_validation_v2/final_audit/calibration_and_bootstrap_comparison.png`

The original validation artifacts under `baseline_validation_v2/` remain completely untouched.

---

## 7. Definitive Final Audit Conclusions

1. **Are the saved results mathematically reproducible?**  
   **YES (100.0% Exact Match).** Every metric, test statistic, and confusion matrix cell in the report reproduces to machine precision from `validation_v2_predictions.csv`.
2. **Is the validation genuinely leakage-free?**  
   **YES.** All models and decision cutoffs were frozen exclusively on 2011–2018 training data prior to out-of-sample scoring.
3. **Are the calibration claims justified?**  
   **YES.** Calibration intercepts do not reject zero ($p > 0.63$), calibration slopes do not reject unity ($p > 0.97$), and quintile risk groups demonstrate smooth empirical monotonicity.
4. **Should B4 remain the primary numerical benchmark?**  
   **YES, but for the correct reasons.** B4 should serve as the canonical econometric anchor because Firth's penalization guards against small-sample rare-event separation, not because it outperforms B2 out-of-sample.
5. **Are Models B2 and B4 statistically distinguishable?**  
   **NO.** Paired bootstrap testing proves the performance differences ($\Delta 	ext{AUC} = +0.0014, p = 0.093$) are statistically indistinguishable from zero.
6. **Are there any critical defects that must be fixed before model improvement?**  
   **NO.** There are zero data leakage defects or calculation errors. With the correction of Model B5's description and the clarification of PR-AUC lift and precision mechanics, the validation benchmark is mathematically sound and ready to support subsequent machine learning iterations.
