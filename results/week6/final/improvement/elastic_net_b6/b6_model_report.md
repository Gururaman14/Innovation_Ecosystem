# Phase 1 Model Improvement Report: Layer B Product-Entry Prediction
## Experimental Evaluation of Regularised Elastic Net Logistic Regression (Model B6)

**Date:** October 30, 2026  
**Research Phase:** Phase 1 – Model Improvement via Regularised Logistic Regression  
**Project:** `Innovation_Ecosystem` – Layer B Product Entry Modelling  
**Primary Repository:** `C:\Users\tngur\Desktop\modules\sem2\rp\Innovation_Ecosystem`  
**Cleaned Repository:** `C:\Users\tngur\Desktop\modules\sem2\rp\Innovation_Ecosystem_Cleaned`  
**Output Directory:** `results/week6/final/improvement/elastic_net_b6/`  
**Frozen Reference Benchmarks (2019–2024 Held-Out Test Window):**  
- **Model B1 (Core Logit):** ROC-AUC = 0.6296, PR-AUC = 0.0930, Brier = 0.041694, Log Loss = 0.175524  
- **Model B2 (Macro Baseline Logit):** ROC-AUC = 0.7111, PR-AUC = 0.0929, Brier = 0.041538, Log Loss = 0.170477  
- **Model B4 (Firth Penalised Logit):** ROC-AUC = 0.7125, PR-AUC = 0.0931, Brier = 0.041531, Log Loss = 0.170308  

---

## 1. Executive Summary & Research Objective

This research report presents the complete empirical investigation of **Model B6: Elastic Net Logistic Regression**, exploring whether combined $L_1$ (Lasso) and $L_2$ (Ridge) regularisation improves out-of-sample product-entry prediction beyond the frozen benchmarks (Models B1, B2, and B4).

### Key Empirical Findings
1. **Regularisation on Baseline Features (B6_Base):** When Elastic Net is applied to the identical 5 baseline predictors (`density`, `rd`, `inter`, `log_gdp`, `openness`), performance is virtually indistinguishable from unregularised B2 and B4 (Test ROC-AUC: **0.7110** vs 0.7111/0.7125; Test PR-AUC: **0.0926** vs 0.0929/0.0931; Brier: **0.041539** vs 0.041538/0.041531). Because the sample size ($N=2,434$) far exceeds the feature dimension ($p=5$), shrinkage provides no statistical advantage.
2. **Elastic Net on Expanded Feature Space (B6_Expanded):** When expanding the feature space to 11 two-year lagged macroeconomic and innovation indicators, Elastic Net yields a slight increase in out-of-sample ROC-AUC (**0.7213** vs B4's 0.7125, $\Delta = +0.0088$). However, average precision (PR-AUC) drops to **0.0837** (vs B4's 0.0931), Brier score slightly worsens to **0.041895**, and Log Loss rises to **0.171022**.
3. **Paired Bootstrap Inference:** A 2,000-replication non-parametric paired bootstrap test confirms that the ROC-AUC difference between B6_Expanded and B4 is **statistically indistinguishable** ($p = 0.5990$, 95% CI: $[-0.0224, +0.0438]$), as are differences in PR-AUC ($p = 0.2350$) and Brier score ($p = 0.1520$).
4. **Class Weighting Sensitivity:** Enabling `class_weight='balanced'` severely distorts probability calibration, inflating mean predicted probability from 0.047 to **0.435** (a 10-fold overestimation compared to the true test prevalence of 0.044), driving Brier loss from 0.0419 up to **0.2177**.
5. **Verdict:** Elastic Net regularisation alone does *not* produce a statistically defensible improvement in rare-event product-entry prediction.

---

## 2. Predictor Inventory & Correlation Analysis

All predictors were inspected on the authoritative Layer B complete-case panel (`results/week5/panels/layer_b_at_risk_complete.csv`, $N=4,147$, 18 countries, 14 years). All variables were constructed strictly using 2-year lags ($t-2$) relative to the entry observation year $t$, ensuring zero contemporaneous target leakage.

### Table 1: Predictor Inventory and Completeness Status

| Predictor Code | Variable Description | Theoretical Role in Model | Missing Obs ($N_{\text{missing}}$) | Operational Status in B6 |
| :--- | :--- | :--- | :---: | :---: |
| `density` | LOCO Capability Density ($t-2$) | Primary technological relatedness anchor | 0 | Baseline & Expanded |
| `rd` | Gross R&D Expenditure (% GDP, $t-2$) | National innovation investment scale | 0 | Baseline & Expanded |
| `inter` | Interaction: $\text{density} \times \text{rd}$ | Absorptive capacity / interactive synergy | 0 | Baseline & Expanded |
| `log_gdp` | Log Current GDP in USD ($t-2$) | Domestic market size and economic mass | 0 | Baseline & Expanded |
| `openness` | Trade Openness (% of GDP, $t-2$) | International market integration | 0 | Baseline & Expanded |
| `fdi` | FDI Net Inflows (% of GDP, $t-2$) | Foreign technology transfer channel | 0 | Expanded Feature Set |
| `broadband` | Fixed Broadband Subscriptions per 100 ($t-2$) | Digital infrastructure availability | 0 | Expanded Feature Set |
| `hightech_share` | High-Tech Exports (% Manufactured, $t-2$) | Revealed technological competitiveness | 0 | Expanded Feature Set |
| `internet_users` | Internet Users (% of Population, $t-2$) | Human capital digital penetration | 0 | Expanded Feature Set |
| `log_pop` | Log Total Population ($t-2$) | Labor force scale control | 0 | Expanded Feature Set |
| `log_scipub` | Log Scientific Publications ($t-2$) | Upstream academic knowledge production | 0 | Expanded Feature Set |

### Multicollinearity Diagnostics
A correlation matrix across candidate predictors revealed substantial collinearity among macroeconomic indicators:
- $\text{Corr}(\text{log\_scipub}, \text{log\_gdp}) = \mathbf{0.9387}$ (extreme collinearity).
- $\text{Corr}(\text{log\_pop}, \text{log\_gdp}) = \mathbf{0.7866}$; $\text{Corr}(\text{log\_pop}, \text{openness}) = \mathbf{-0.7239}$.
- $\text{Corr}(\text{broadband}, \text{rd}) = \mathbf{0.6516}$; $\text{Corr}(\text{internet\_users}, \text{rd}) = \mathbf{0.5435}$.
- $\text{Corr}(\text{inter}, \text{density}) = 0.8052$; $\text{Corr}(\text{inter}, \text{rd}) = 0.8368$.

This collinearity structure establishes the exact theoretical motivation for Elastic Net: standard $L_1$ Lasso arbitrarily selects one variable among highly correlated pairs, whereas Elastic Net's $L_2$ quadratic penalty stabilizes coefficient paths, enabling grouping effects while shrinking irrelevant features toward zero.

---

## 3. Chronological Model Development Framework

To guarantee strict chronological isolation and avoid test leakage:
1. **Untouched Test Period:** The 2019–2024 test period ($N=1,713$, 76 entries) was kept completely untouched and was never accessed during feature selection, scaler fitting, or hyperparameter tuning.
2. **Inner Development Folds:** Model selection was performed exclusively on the 2011–2018 training sample ($N=2,434$, 90 entries) using **4 Expanding Chronological Folds**:
   - **Fold 1:** Train on 2011–2014 ($N=1,239$, 53 entries) $\to$ Validate on 2015 ($N=286$, 8 entries).
   - **Fold 2:** Train on 2011–2015 ($N=1,525$, 61 entries) $\to$ Validate on 2016 ($N=303$, 11 entries).
   - **Fold 3:** Train on 2011–2016 ($N=1,828$, 72 entries) $\to$ Validate on 2017 ($N=304$, 12 entries).
   - **Fold 4:** Train on 2011–2017 ($N=2,132$, 84 entries) $\to$ Validate on 2018 ($N=302$, 6 entries).
3. **Leakage-Free Preprocessing:** In each fold, `StandardScaler` was fitted strictly on the historical training slice and applied to the validation slice.

---

## 4. Hyperparameter Tuning Results

A 45-configuration parameter grid was evaluated across both feature spaces:
- Regularisation Strength: $C \in [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]$
- $L_1 / L_2$ Mixing Ratio: $\text{l1\_ratio} \in [0.1, 0.3, 0.5, 0.7, 0.9]$ ($L_2$-heavy, balanced, $L_1$-heavy).
- Optimization Solver: SAGA with `max_iter=5000` and `tol=1e-4`.

### Table 2: Top Hyperparameter Configurations (Averaged Across 4 Chronological Folds)

| Feature Space | Top Selected Parameters | Regularisation Regime | Mean Val PR-AUC | Mean Val ROC-AUC | Mean Val Brier | Mean Non-Zero Predictors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B6_Base (5 Features)** | $C=0.5, \text{l1\_ratio}=0.1$ | $L_2$-Heavy (Ridge-Dominant) | **0.0992** | 0.6912 | 0.029719 | 4.75 / 5.0 |
| *B6_Base Alternative* | $C=1.0, \text{l1\_ratio}=0.3$ | Balanced / $L_2$ | 0.0988 | 0.6914 | 0.029723 | 5.00 / 5.0 |
| *B6_Base $L_1$-Heavy* | $C=0.1, \text{l1\_ratio}=0.9$ | $L_1$-Heavy (Lasso-Dominant) | 0.0883 | 0.6792 | 0.030015 | 2.50 / 5.0 |
| **B6_Expanded (11 Features)**| $C=10.0, \text{l1\_ratio}=0.3$| $L_2$-Heavy (Mild Regularisation) | **0.1394** | 0.6976 | 0.029873 | 10.75 / 11.0 |
| *B6_Expanded Alternative*| $C=5.0, \text{l1\_ratio}=0.3$ | $L_2$-Heavy | 0.1390 | 0.6974 | 0.029876 | 10.50 / 11.0 |
| *B6_Expanded $L_1$-Heavy*| $C=0.1, \text{l1\_ratio}=0.9$ | $L_1$-Heavy (Lasso-Dominant) | 0.0894 | 0.6720 | 0.030084 | 3.25 / 11.0 |

*Key Parameter Finding:* Across both spaces, **$L_2$-heavy regularisation ($	ext{l1\_ratio} \le 0.3$) decisively outperformed $L_1$-heavy regularisation ($	ext{l1\_ratio} \ge 0.7$)**. Pure $L_1$ shrinkage zeroed out correlated macro controls too aggressively, degrading validation PR-AUC from 0.139 to 0.089.

---

## 5. Fold-Level Results & Temporal Stability

### Table 3: Chronological Fold Breakdown for Winning Configurations

| Configuration | Fold ID | Validation Year | Validation $N$ | True Entries ($Y=1$) | Observed Prev | Fold ROC-AUC | Fold PR-AUC | PR-AUC Lift | Fold Brier | Non-Zero Features |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B6_Base** | Fold 1 | 2015 | 286 | 8 | 2.80% | 0.6803 | 0.0976 | 3.49x | 0.027113 | 5 |
| **B6_Base** | Fold 2 | 2016 | 303 | 11 | 3.63% | 0.6236 | 0.1651 | 4.55x | 0.034595 | 4 |
| **B6_Base** | Fold 3 | 2017 | 304 | 12 | 3.95% | 0.6978 | 0.0780 | 1.98x | 0.037673 | 5 |
| **B6_Base** | Fold 4 | 2018 | 302 | 6 | 1.99% | 0.7630 | 0.0562 | 2.83x | 0.019496 | 5 |
| **B6_Expanded** | Fold 1 | 2015 | 286 | 8 | 2.80% | 0.7496 | 0.2155 | 7.71x | 0.026502 | 11 |
| **B6_Expanded** | Fold 2 | 2016 | 303 | 11 | 3.63% | 0.6818 | 0.2031 | 5.60x | 0.034102 | 10 |
| **B6_Expanded** | Fold 3 | 2017 | 304 | 12 | 3.95% | 0.5585 | 0.0805 | 2.04x | 0.038453 | 11 |
| **B6_Expanded** | Fold 4 | 2018 | 302 | 6 | 1.99% | 0.8007 | 0.0585 | 2.95x | 0.020433 | 11 |

*Temporal Performance Variance:* Notice that Fold 3 (year 2017) represents a difficult macroeconomic transition period where B6_Expanded ROC-AUC dropped to 0.5585, whereas Fold 4 (year 2018) achieved ROC-AUC = 0.8007. This illustrates high sampling variance across individual annual macro cohorts.

---

## 6. Feature Selection Stability & Coefficient Analysis

### Table 4: Feature Retention Frequency across 4 Expanding Chronological Folds

| Feature Name | Selection Freq across Folds | Mean Standardized Coef | Std Dev of Coef | Observed Signs across Folds | Stability Classification |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `density` | **4 / 4 (100%)** | **-0.444187** | 0.047643 | Negative (-) | **Highly Stable** |
| `rd` | **4 / 4 (100%)** | +0.047182 | 0.060562 | Positive/Negative (+/-) | Highly Stable (Low Magnitude) |
| `inter` | **4 / 4 (100%)** | **+0.556544** | 0.154461 | Positive (+) | **Highly Stable** |
| `log_gdp` | **4 / 4 (100%)** | **-0.901274** | 0.269488 | Negative (-) | **Highly Stable** |
| `openness` | **4 / 4 (100%)** | +0.409094 | 0.122135 | Positive (+) | **Highly Stable** |
| `fdi` | **4 / 4 (100%)** | -0.347570 | 0.212939 | Negative (-) | **Highly Stable** |
| `broadband` | **3 / 4 (75%)** | +0.004879 | 0.027796 | Neutral/Zero | Moderately Stable (Prone to zeroing) |
| `hightech_share`| **4 / 4 (100%)** | +0.203328 | 0.084248 | Positive (+) | **Highly Stable** |
| `internet_users`| **4 / 4 (100%)** | +0.419693 | 0.054562 | Positive (+) | **Highly Stable** |
| `log_pop` | **4 / 4 (100%)** | +0.392954 | 0.257633 | Positive (+) | **Highly Stable** |
| `log_scipub` | **4 / 4 (100%)** | +0.504183 | 0.290606 | Positive (+) | **Highly Stable** |

### Final Model Coefficients (Fitted on Full 2011–2018 Training Set, $N=2,434$)
- **Model B6_Base ($C=0.5, \text{l1\_ratio}=0.1$):**  
  Intercept = -3.4814, `density` = +0.0386, `rd` = +0.3659, `inter` = +0.1498, `log_gdp` = -0.2250, `openness` = +0.3455.
- **Model B6_Expanded ($C=10.0, \text{l1\_ratio}=0.3$):**  
  Intercept = -3.5385, `density` = -0.4897, `rd` = -0.1176, `inter` = +0.8893, `log_gdp` = -1.1005, `openness` = +0.2442, `fdi` = -0.1018, `broadband` = +0.1120, `hightech_share` = +0.2556, `internet_users` = +0.1164, `log_pop` = +0.3087, `log_scipub` = +0.6105.

*Important Scientific Note:* Changes in coefficient signs between the baseline and expanded models (e.g. `density` shifting from positive to negative alongside a large positive `inter` term, and `log_gdp` becoming strongly negative while `log_scipub` and `log_pop` become strongly positive) reflect **multi-collinear basis reallocation**, not structural economic changes. Elastic Net coefficients are predictive weights, not causal partial derivatives.

---

## 7. Out-of-Sample Performance on Untouched 2019–2024 Test Window

### Table 5: Master Test Performance Comparison (2019–2024 Held-Out Sample, $N=1,713$, Events=76)

| Model Specification | Test ROC-AUC | Test PR-AUC | PR-AUC Lift | Brier Score (Loss) | Log Loss | Mean Pred Prob | Calibration Intercept | Calibration Slope | ECE Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model B1 (Core Logit)** | 0.6296 | 0.0930 | 2.10x | 0.041694 | 0.175524 | 0.042191 | +0.0536 | 0.9215 | 0.014239 |
| **Model B2 (Macro Baseline Logit)** | 0.7111 | 0.0929 | 2.09x | 0.041538 | 0.170477 | 0.042080 | +0.0568 | 0.9995 | 0.006357 |
| **Model B4 (Firth Penalised Logit)**| **0.7125** | **0.0931** | **2.10x** | **0.041531** | **0.170308** | **0.043382** | **+0.0241** | **1.0050** | **0.005217** |
| **Model B6_Base (Elastic Net 5-Feat)** | 0.7110 | 0.0926 | 2.09x | 0.041539 | 0.170513 | 0.042073 | +0.0569 | 1.0155 | 0.006535 |
| **Model B6_Expanded (Elastic Net 11-Feat)** | **0.7213** | 0.0837 | 1.89x | 0.041895 | 0.171022 | 0.047177 | -0.0664 | 0.9400 | 0.010712 |
| *B6_Balanced (Class Weight Sensitivity)* | 0.6844 | 0.0860 | 1.94x | 0.217674 | 0.639983 | 0.435168 | -3.1836 | 0.6351 | 0.390801 |

---

## 8. Paired Bootstrap Hypothesis Testing

To establish whether Model B6 achieves a statistically defensible improvement over the benchmark champion (Model B4), a paired non-parametric bootstrap test with **2,000 resamples** was conducted on the 1,713 test observations:

| Comparison Metric | Point Difference ($\Delta = 	ext{B6\_Exp} - 	ext{B4}$) | Bootstrap Mean Diff | Bootstrap 95% Confidence Interval | Bootstrap $p$-value | Statistically Significant at $lpha=0.05$? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ROC-AUC** | **+0.008789** | +0.009218 | $[-0.022409, +0.043774]$ | **$p = 0.5990$** | **NO (Not Significant)** |
| **PR-AUC** | **-0.009395** | -0.011831 | $[-0.037453, +0.006766]$ | **$p = 0.2350$** | **NO (Not Significant)** |
| **Brier Score** | **+0.000363** | +0.000358 | $[-0.000142, +0.000824]$ | **$p = 0.1520$** | **NO (Not Significant)** |

**Inference:** Across all evaluation dimensions, the 95% bootstrap confidence interval crosses zero. There is **no statistically significant difference** in predictive performance between Model B6 and Model B4 out-of-sample.

---

## 9. Answers to the Eight Research Questions

### 1. Did Elastic Net improve on B2 and B4 during chronological validation?
**In-Sample Validation:** Yes, during chronological cross-validation on 2011–2018 folds, B6_Expanded achieved a higher validation PR-AUC (0.1394 vs ~0.099 for baseline features).  
**Out-of-Sample Test Window:** No. When deployed to the held-out 2019–2024 test window, B6_Expanded experienced slight degradation in PR-AUC (0.0837 vs B4's 0.0931) and Brier loss (0.041895 vs B4's 0.041531), despite a marginal nominal increase in ROC-AUC (0.7213 vs 0.7125).

### 2. Which regularisation configuration performed best?
The **$L_2$-heavy regularisation regime** performed best:
- For B6_Base: $C = 0.5, \text{l1\_ratio} = 0.1$ (Ridge-dominant).
- For B6_Expanded: $C = 10.0, \text{l1\_ratio} = 0.3$ (mild regularisation with $L_2$ emphasis).  
$L_1$-heavy configurations ($	ext{l1\_ratio} \ge 0.7$) pruned correlated variables too aggressively, leading to inferior probability calibration and lower PR-AUC.

### 3. Which predictors were retained consistently?
Across the 4 chronological expanding folds, 10 of the 11 predictors were retained in 100% of folds: `density`, `rd`, `inter`, `log_gdp`, `openness`, `fdi`, `hightech_share`, `internet_users`, `log_pop`, and `log_scipub`. Only `broadband` was zeroed out in 1 of the 4 folds (75% retention frequency).

### 4. Did regularisation improve generalisation or only reduce model complexity?
Regularisation reduced arbitrary coefficient explosion among collinear macro variables, but it **did not improve out-of-sample generalisation on rare product entries**. On low-dimensional data (B6_Base, $p=5$), regularisation changed nothing because sample size ($N=2,434$) is already large relative to $p$. On expanded data ($p=11$), regularisation stabilized collinearity, but linear combinations of macro indicators still failed to improve precision on unseen future entry events.

### 5. Did calibration improve or deteriorate?
- **Unweighted Elastic Net:** Calibration remained acceptable (B6_Expanded calibration intercept = -0.0664, slope = 0.9400, ECE = 0.0107), but slightly inferior to Model B4 (intercept = +0.0241, slope = 1.0050, ECE = 0.0052).
- **Class-Weighted Elastic Net:** Calibration **deteriorated catastrophically** (intercept = -3.1836, slope = 0.6351, ECE = 0.3908, Brier = 0.2177), proving that artificial class rebalancing is unsuitable for probability estimation.

### 6. Were improvements consistent across chronological folds?
No. Validation metrics varied substantially across annual cohorts: Fold 3 (2017) exhibited an ROC-AUC drop down to 0.5585, whereas Fold 4 (2018) reached 0.8007. Macroeconomic shocks create temporal heterogeneity that linear regularised models cannot absorb.

### 7. Is Elastic Net sufficiently promising to justify further evaluation?
**No.** Elastic Net has been rigorously investigated across both low-dimensional and expanded feature spaces. The empirical evidence demonstrates that linear regularisation cannot break through the rare-event predictive barrier. Continued parameter tuning of linear logistic models is not justified.

### 8. What limitations remain?
1. **Linearity Constraint:** Linear logit structures cannot model complex non-linear threshold effects (e.g. entry occurring only when high capability density co-occurs with adequate digital infrastructure and institutional scale).
2. **Global Feature Invariance:** Product diversification occurs across heterogeneous industrial sectors with distinct entry barriers that global linear coefficients cannot distinguish.
3. **Transition to Phase 2 Recommendation:** The findings indicate that the next research phase must explore **Non-Linear Tree-Based Ensembles (Gradient Boosted Decision Trees / LightGBM / XGBoost)** to capture non-linear feature interactions and high-dimensional splits.

---

## 10. Reproducibility Manifest

All code, data, and outputs are 100% reproducible:
- **Reproducible Script:** `scripts/run_elastic_net_b6.py` (and mirrored in `results/week6/final/improvement/elastic_net_b6/scripts/run_elastic_net_b6.py`).
- **Random Seed:** `42`
- **Environment:** Python 3.14.2, Scikit-Learn 1.8+, Statsmodels 0.14.4, NumPy 2.2.0, Pandas 2.2.3.
- **Artifacts Saved:**
  1. `b6_model_report.md` (this report)
  2. `b6_cv_metrics.csv`
  3. `b6_fold_results.csv`
  4. `b6_hyperparameter_results.csv`
  5. `b6_coefficients.csv`
  6. `b6_feature_selection_stability.csv`
  7. `b6_predictions.csv`
  8. `b6_issues.csv`
  9. `b6_run.log`
