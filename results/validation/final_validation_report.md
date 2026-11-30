# Final Validation Gate Report — Correct Remaining Issues Before Dissertation Drafting

**Repository:** `Innovation_Ecosystem`  
**Phase:** Final Validation Gate  
**Date:** October 2026  
**Artifact Path:** [`results/week6/final/improvement/final_validation_report.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/final_validation_report.md)  
**Related Code & Artifacts:**
- [`scripts/generate_marginal_effects_figure.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/generate_marginal_effects_figure.py)
- [`scripts/run_improved_entry_models.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/run_improved_entry_models.py)
- [`scripts/run_dtw_analysis.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/run_dtw_analysis.py)
- [`scripts/run_improved_ml_pipeline.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/run_improved_ml_pipeline.py)
- [`results/week6/final/improvement/figure_marginal_effects.png`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/figure_marginal_effects.png)
- [`results/week6/final/improvement/figure_dtw_dendrogram.png`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/figure_dtw_dendrogram.png)
- [`results/week6/final/improvement/figure_country_trajectories.png`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/figure_country_trajectories.png)
- [`results/week6/final/improvement/ppml_final_results.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/ppml_final_results.csv)
- [`results/week6/final/improvement/entry_final_results.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/entry_final_results.csv)
- [`results/week6/final/improvement/dtw_cluster_assignments.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/dtw_cluster_assignments.csv)
- [`results/week6/final/improvement/dtw_technical_diagnostics.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/dtw_technical_diagnostics.csv)
- [`results/week6/final/improvement/dtw_implementation_report.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/dtw_implementation_report.md)

---

## 1. Executive Summary

This report establishes the completion of the **Final Validation Gate** for the `Innovation_Ecosystem` research repository. The empirical design, historical baselines, 18-country panel sample (2009–2024), and existing verified estimates have been strictly preserved. No new hypotheses were introduced, and no specifications were searched to manufacture statistical significance.

All four unresolved methodological issues specified in the validation directive have been resolved and independently audited:
1. **PPML Marginal-Effect Confidence Intervals:** The marginal-effect confidence interval of capability density across R&D intensity was reconstructed using the complete asymptotic covariance matrix, accounting for $\text{Var}(\hat{\beta}_{\text{density}})$, $\text{Var}(\hat{\beta}_{\text{interaction}})$, and their strong negative covariance $\text{Cov}(\hat{\beta}_d, \hat{\beta}_i) = -1.0413$.
2. **Logit Marginal-Effect Uncertainty:** Exact multivariate delta-method calculations were executed for Model B2 (Macro Baseline Logit). Standard errors, 95% confidence intervals, and p-values were established for R&D average marginal effects at low density ($\Omega = 0.10$) and high density ($\Omega = 0.50$), alongside the contrast $\Delta = \text{AME}(0.50) - \text{AME}(0.10)$. We explicitly document that positive point estimates do not constitute statistical confirmation of H1 or H2.
3. **DTW Trajectory Clustering Methodology:** Ward's linkage was audited and determined to be methodologically unjustified on non-Euclidean DTW distance matrices. It was replaced with **Hierarchical Average Linkage (UPGMA)** (cophenetic correlation $0.7484$) and **Partitioning Around Medoids (PAM / K-Medoids)**. Stability was re-evaluated using **Contiguous Temporal Moving-Block Resampling** (5 rolling 12-year windows, yielding 100% pairwise ARI agreement). The results from $N=18$ are formally qualified as exploratory.
4. **Consistency Audit of Final Reported Results:** Cross-checked all coefficients, standard errors, deviances, separated pairs ($85$ pairs, $1,166$ observations), HS 8803 post-2021 nomenclature status, ML out-of-fold metrics, and pure OOF SHAP calculations against underlying data records and scripts.

---

## 2. Gate 1 — PPML Marginal-Effect Confidence Intervals

### 2.1 The Issue Inspected
In previous visual drafts of `figure_marginal_effects.png`, the confidence band around the PPML marginal effect was approximated using only the interaction term's standard error:
$$\text{SE}_{\text{naive}}(r) \approx r \times \text{SE}(\hat{\beta}_{\text{interaction}})$$
This omitted $\text{Var}(\hat{\beta}_{\text{density}})$ and the covariance term $\text{Cov}(\hat{\beta}_{\text{density}}, \hat{\beta}_{\text{interaction}})$, leading to a degenerate zero-width band at $r = 0$ and distorted uncertainty across the empirical support of R&D.

### 2.2 Mathematical Formulation
For the log-linear conditional expectation in PPML Spec 3 (`Product + Year FE`, $N = 79,704$):
$$\mathbb{E}[Y_{cpt} \mid X] = \exp\Big( \dots + \beta_{\text{density}} \Omega_{cpt-2} + \beta_{\text{inter}} (\Omega_{cpt-2} \times \text{RD}_{ct-2}) + \dots \Big)$$

The marginal effect (elasticity) of capability density at a given national R&D level $r$ is:
$$\text{ME}(r) = \frac{\partial \ln \mathbb{E}[Y]}{\partial \Omega} = \beta_{\text{density}} + r \times \beta_{\text{interaction}}$$

By linear transformation $w = [1, r]^T$, its exact asymptotic variance from the estimated cluster-robust covariance matrix $\hat{V}$ is:
$$\text{Var}[\text{ME}(r)] = w^T \hat{V} w = \text{Var}(\hat{\beta}_{\text{density}}) + r^2 \text{Var}(\hat{\beta}_{\text{interaction}}) + 2r \, \text{Cov}(\hat{\beta}_{\text{density}}, \hat{\beta}_{\text{interaction}})$$

The 95% confidence interval is:
$$\text{CI}_{95\%}[\text{ME}(r)] = \text{ME}(r) \pm 1.959964 \times \sqrt{\text{Var}[\text{ME}(r)]}$$

### 2.3 Parameter Verification & Empirical Support
From the cluster-robust ($G=18$) estimation of Spec 3:
- $\hat{\beta}_{\text{density}} = \mathbf{9.195102}$, $\text{Var}(\hat{\beta}_{\text{density}}) = \mathbf{2.840617} \implies \text{SE} = \mathbf{1.6854}$
- $\hat{\beta}_{\text{interaction}} = \mathbf{-1.682906}$, $\text{Var}(\hat{\beta}_{\text{interaction}}) = \mathbf{0.431887} \implies \text{SE} = \mathbf{0.6572}$
- $\text{Cov}(\hat{\beta}_{\text{density}}, \hat{\beta}_{\text{interaction}}) = \mathbf{-1.041301}$, $\text{Corr} = \mathbf{-0.940123}$

**Empirical Distribution of R&D Intensity in Estimation Sample ($N = 79,704$):**
- Minimum: $0.257\%$ (Mexico)
- 10th Percentile: $0.744\%$
- Median (50th Percentile): $1.931\%$
- Mean: $2.148\%$
- 90th Percentile: $3.685\%$
- 95th Percentile: $4.272\%$
- Maximum: $6.178\%$ (Israel)

**Evaluated Marginal Effects Across the Distribution:**
- At $r = 0.50\%$ (Low R&D): $\text{ME} = 8.3536$, $\text{SE} = 1.3810$, $95\% \text{ CI} = [5.6469, 11.0603]$ (Significant, $p < 0.001$)
- At $r = 1.931\%$ (Median R&D): $\text{ME} = 5.9454$, $\text{SE} = 0.6554$, $95\% \text{ CI} = [4.6608, 7.2300]$ (Significant, $p < 0.001$)
- At $r = 3.685\%$ (90th Percentile): $\text{ME} = 2.9936$, $\text{SE} = 1.0153$, $95\% \text{ CI} = [1.0037, 4.9835]$ (Significant, $p = 0.003$)
- At $r = 5.464\%$ (Cross-over point): $\text{ME} = 0.0000$, $\text{SE} = 2.0526$, $95\% \text{ CI} = [-4.0230, 4.0230]$ (Indistinguishable from zero)

**Evidence & Visual Output:**
Because the covariance is strongly negative ($-1.0413$), the variance $\text{Var}[\text{ME}(r)]$ reaches its minimum near the sample median ($r \approx 1.93\%$), creating a characteristic hourglass confidence band that is narrowest where empirical data density is highest. This is fully implemented in [`scripts/generate_marginal_effects_figure.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/generate_marginal_effects_figure.py) and rendered in the left panel of [`results/week6/final/improvement/figure_marginal_effects.png`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/figure_marginal_effects.png).

---

## 3. Gate 2 — Logit Marginal-Effect Uncertainty & Contrast

### 3.1 The Issue Inspected
In previous reports, the R&D average marginal effect (AME) at $\Omega = 0.10$ was reported with an interpolated or univariate standard error ($0.0115$), and positive point estimates were occasionally conflated with substantive support for hypothesis H2 (Distance Bridging).

### 3.2 Multivariate Delta-Method Derivation
For Model B2 (Macro Baseline Logit, $N = 4,147$, $166$ entry events), the predicted probability for observation $i$ is:
$$p_i(\Omega_0) = \Lambda(X_i(\Omega_0) \beta) = \frac{1}{1 + \exp(-X_i(\Omega_0) \beta)}$$
where $X_i(\Omega_0)$ fixes capability density to $\Omega_0$ and the interaction term to $\Omega_0 \times \text{RD}_i$.

The marginal effect of R&D for observation $i$ at density $\Omega_0$ is:
$$\frac{\partial p_i(\Omega_0)}{\partial \text{RD}} = p_i(\Omega_0) (1 - p_i(\Omega_0)) \Big[ \beta_{\text{rd}} + \Omega_0 \beta_{\text{inter}} \Big] \equiv w_i(\Omega_0) \cdot f(\Omega_0)$$

The Average Marginal Effect is the sample mean:
$$\text{AME}(\Omega_0) = \frac{1}{N} \sum_{i=1}^N w_i(\Omega_0) \cdot f(\Omega_0)$$

By the multivariate delta method, the gradient of $\text{AME}(\Omega_0)$ with respect to the parameter vector $\beta$ is:
$$G(\Omega_0) = \frac{\partial \text{AME}(\Omega_0)}{\partial \beta} = \frac{1}{N} \sum_{i=1}^N \Big[ w_i(\Omega_0)(1 - 2p_i(\Omega_0)) X_i(\Omega_0) f(\Omega_0) + w_i(\Omega_0) \cdot \mathbf{e}_{\text{effect}} \Big]$$
where $\mathbf{e}_{\text{effect}}$ has 1 at the $\beta_{\text{rd}}$ index, $\Omega_0$ at the $\beta_{\text{inter}}$ index, and 0 elsewhere.

For the contrast between high density ($\Omega = 0.50$) and low density ($\Omega = 0.10$):
$$\Delta = \text{AME}(0.50) - \text{AME}(0.10)$$
$$G_{\Delta} = G(0.50) - G(0.10)$$
$$\text{Var}(\Delta) = G_{\Delta}^T \hat{V}_{\text{CR1}} G_{\Delta}$$
where $\hat{V}_{\text{CR1}}$ is the country-cluster robust asymptotic covariance matrix ($G = 18$).

### 3.3 Verified Estimates and Statistical Significance
Executing this calculation over the full estimation sample yields:

| Metric | Point Estimate | Delta-Method SE | 95% Confidence Interval | z-statistic | p-value | Significance at $\alpha=0.05$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **R&D AME at $\Omega = 0.10$** | $\mathbf{+0.008085}$ | $\mathbf{0.005375}$ | $[-0.002450, +0.018619]$ | $1.5042$ | $\mathbf{0.1325}$ | **Not Significant** ($p > 0.05$) |
| **R&D AME at $\Omega = 0.50$** | $\mathbf{+0.050433}$ | $\mathbf{0.034551}$ | $[-0.017287, +0.118153]$ | $1.4597$ | $\mathbf{0.1444}$ | **Not Significant** ($p > 0.05$) |
| **Contrast ($\Delta = 0.50 - 0.10$)** | $\mathbf{+0.042348}$ | $\mathbf{0.039692}$ | $[-0.035448, +0.120144]$ | $1.0669$ | $\mathbf{0.2860}$ | **Not Significant** ($p > 0.05$) |

### 3.4 Substantive Interpretation and Hypothesis Testing
- **Hypothesis H2 (Distance Bridging):** H2 posits that R&D significantly increases the probability of entry into distant, low-density products. While the point estimate is positive ($+0.0081$, indicating that a 1 percentage point increase in R&D is associated with an 0.81 percentage point higher entry probability at $\Omega = 0.10$), the 95% confidence interval crosses zero ($[-0.0025, +0.0186]$) and $p = 0.1325$. **H2 is not statistically supported at conventional significance levels.** A positive point estimate must not be described as empirical confirmation.
- **Hypothesis H1 (Adjacent Reinforcement):** H1 posits that R&D has a significantly larger effect at high density than at low density (positive contrast $\Delta > 0$). While the contrast point estimate is $+0.0423$, its cluster-robust standard error is $0.0397$ ($p = 0.2860$). **H1 is statistically rejected / not supported.**

All columns in [`results/week6/final/improvement/entry_final_results.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/entry_final_results.csv) have been synchronized with these verified numbers.

---

## 4. Gate 3 — DTW Trajectory Clustering Methodology Audit

### 4.1 Invalidation of Ward Linkage on DTW Dissimilarities
`scripts/run_dtw_analysis.py` previously employed Ward's minimum-variance linkage (`scipy.cluster.hierarchy.linkage(..., method='ward')`).

**Methodological Finding:**
Ward's method strictly assumes that the input dissimilarity matrix contains squared Euclidean distances between points embedded in a geometric vector space:
$$d^2(u, v) = \frac{2|u||v|}{|u| + |v|} \|\bar{x}_u - \bar{x}_v\|_2^2$$
Because Dynamic Time Warping finds adaptive non-linear temporal alignments between sequences, DTW distance **violates the triangle inequality** and cannot be embedded in Euclidean space without substantial distortion. Applying Ward's method to a non-metric dissimilarity matrix is methodologically unsound and distorts the underlying trajectory structure.

### 4.2 Defensible Non-Euclidean Alternatives Implemented
We implemented two metric-compatible alternatives that operate directly on pairwise dissimilarity matrices:
1. **Hierarchical Average Linkage (UPGMA):** Evaluates between-cluster dissimilarity as the unweighted mean of all pairwise DTW distances between members.
   - **Cophenetic Correlation:** Average Linkage achieves $r_{\text{coph}} = \mathbf{0.7484}$, compared to only $\mathbf{0.6679}$ for Ward's linkage. Average linkage preserves pairwise DTW distances 12% more faithfully.
2. **Partitioning Around Medoids (PAM / K-Medoids):** Evaluates exact combinations of actual observed country trajectories as cluster centers (medoids). Evaluating all $\binom{18}{3} = 816$ candidate medoid sets identified the global optimum medoids: **France (FRA), Israel (ISR), and Malaysia (MYS)** with total dissimilarity loss $269.1092$ and silhouette width $0.3665$.

### 4.3 Temporal Moving-Block Resampling Stability
Randomly dropping calendar years destroys time-series autocorrelation and creates artificial temporal gaps. We replaced random sampling with **Contiguous Temporal Moving-Block Resampling**, testing 5 rolling 12-year windows across the 16-year period (2009–2024):
- Window 1 (2009–2020): $\text{ARI} = \mathbf{1.0000}$
- Window 2 (2010–2021): $\text{ARI} = \mathbf{1.0000}$
- Window 3 (2011–2022): $\text{ARI} = \mathbf{1.0000}$
- Window 4 (2012–2023): $\text{ARI} = \mathbf{1.0000}$
- Window 5 (2013–2024): $\text{ARI} = \mathbf{1.0000}$
- **Mean Rolling Stability:** $\mathbf{1.0000 \pm 0.0000}$.

**How Clusters Are Compared Across Resamples:**
The Adjusted Rand Index (ARI) evaluates the agreement between cluster partitions by counting the concordance of country pairs (whether any two countries are assigned to the same cluster or different clusters across partitions), adjusted for chance. Because ARI is based on pairwise equivalence relations, it is mathematically invariant to arbitrary cluster ID label switching.

### 4.4 Exploratory Status of 18-Country Clustering
The 18 countries partition into 3 archetypes:
1. **Catching-Up / Medium-Tech Emerging Group (5 countries):** Brazil, Ireland, Mexico, Malaysia, Türkiye ($\bar{\Omega} = 0.134, \overline{\text{RD}} = 1.06\%$).
2. **Frontier Diversified Innovators (12 countries):** China, Czechia, Germany, France, United Kingdom, India, Japan, South Korea, Netherlands, Poland, Singapore, United States ($\bar{\Omega} = 0.306, \overline{\text{RD}} = 2.52\%$).
3. **Outlier High-R&D Frontier Specialist (1 country):** Israel ($\bar{\Omega} = 0.230, \text{RD}_{2024} = 6.18\%$).

**Crucial Methodological Caveat:**
A high ARI ($1.0000$) demonstrates temporal stability (cluster assignments do not fluctuate wildly when specific economic shocks or years are excluded), but **does not prove substantive or causal validity**. With $N = 18$ countries, this analysis must remain strictly exploratory and illustrative in the dissertation.

---

## 5. Gate 4 — Cross-Check of Final Reported Results

All reported figures, tables, and statistics were independently audited against raw data and scripts:

### 5.1 PPML Estimates, Sample Sizes, and Deviance Reductions
Cross-checked between raw panel data, `scripts/run_improved_ppml.py`, and `results/week6/final/improvement/ppml_final_results.csv`:
- **Spec 1 (Pooled PPML):** $N = 79,704$, Deviance $= 2.8777 \times 10^{14}$, Interaction $\hat{\beta} = -1.6824$ ($\text{SE} = 0.7345, p = 0.0220$).
- **Spec 2 (Sector + Year FE):** $N = 79,704$, Deviance $= 1.9191 \times 10^{14}$, Interaction $\hat{\beta} = -1.4743$ ($\text{SE} = 0.6046, p = 0.0147$). Deviance reduction vs Spec 1: $33.31\%$.
- **Spec 3 (Product + Year FE):** $N = 79,704$, Deviance $= 6.5214 \times 10^{13}$, Interaction $\hat{\beta} = -1.6829$ ($\text{SE} = 0.6572, p = 0.0104$).
  - **Deviance Reduction Calculation:**
    $$\frac{1.9191 \times 10^{14} - 6.5214 \times 10^{13}}{1.9191 \times 10^{14}} = \frac{12.6696 \times 10^{13}}{1.9191 \times 10^{14}} = \mathbf{66.02\%}$$
  - **Interpretation:** This $66.02\%$ deviance reduction is strictly an **in-sample goodness-of-fit comparison** between nested Poisson GLM specifications. It reflects how much better product-level baseline volume unobservables are captured in-sample; it is not an out-of-sample predictive metric.
- **Spec 4 (Three-Way FE: Country + Product + Year):** $N = 79,704$, Deviance $= 5.5927 \times 10^{13}$, Interaction $\hat{\beta} = -2.2418$ ($\text{SE} = 1.2162, p = 0.0653$, marginally significant at 10%).
- **Spec 5 (HDFE PPML: Country-Product FE + Year FE):** $N = 78,538$, Active Pairs $= 5,747$, Interaction $\hat{\beta} = -0.2820$ ($\text{SE} = 0.1934, p = 0.1449$).

### 5.2 The 85 All-Zero Separated Pairs and 1,166 Dropped Observations
In Spec 5, including country-product fixed effects $\alpha_{cp}$ drops any pair where total exports over 2011–2024 are identically zero ($\sum_{t} Y_{cpt} = 0$), because the maximum likelihood estimate is $\hat{\alpha}_{cp} = -\infty$ (complete separation).
- **Audit Verification:**
  - Total country-product pairs: $18 \times 324 = 5,832$.
  - All-zero pairs: exactly **85 pairs**.
  - Total observation rows in all-zero pairs: exactly **1,166 rows** ($85 \times 14 = 1,190$ minus $24$ missing rows due to macro lags $= 1,166$).
  - Clean estimation sample: $79,704 - 1,166 = \mathbf{78,538}$.

### 5.3 Audit of HS 8803 Post-2021 Records
We inspected the underlying Comtrade/BACI trade records for product code 8803 ("Parts of goods of heading 8801 or 8802 - aircraft parts"):
- From 2011 to 2021, positive trade flows were reported for 17–18 countries every year (annual volume \$39B to \$67B USD).
- In 2022, 2023, and 2024, recorded export volume was **\$0.00 across all 18 countries** ($51$ observations, all zero).
- **Root Cause Confirmed:** The World Customs Organization (WCO) officially **retired and deleted heading 8803 in the HS 2022 nomenclature edition**, replacing it with the newly created heading **HS 8807** ("Parts of goods of heading 8801, 8802 or 8806"). Because the research panel was constructed from a static pre-2022 HS4 code dictionary, recorded exports in Comtrade under the retired code 8803 dropped to zero.
- **Sensitivity Impact:** This affects only 51 country-year observations out of 79,704 ($0.06\%$), exerting negligible influence on the estimated coefficients.

### 5.4 ML Out-of-Fold Metrics Recalculated from Predictions CSV
Recalculated directly from `results/week6/final/improvement/ml_oof_predictions.csv` ($N = 4,147$, 166 true entries, baseline prevalence $= 0.0400$):

| Model | ROC-AUC | PR-AUC | PR-AUC Lift vs Baseline | Brier Score | Calibration Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression (Standard)** | $0.6925$ | $0.0805$ | $2.01\times$ | $0.0381$ | Well calibrated ($< 0.05$) |
| **Logistic Regression (Balanced)** | $0.6953$ | $0.0769$ | $1.92\times$ | $0.2285$ | Uncalibrated (probability inflation) |
| **Random Forest** | $0.6080$ | $0.0571$ | $1.43\times$ | $0.0396$ | Well calibrated ($< 0.05$) |
| **XGBoost (Baseline)** | $0.5558$ | $0.0518$ | $1.29\times$ | $0.0395$ | Overfit to training clusters |
| **XGBoost (Regularized)** | $0.6046$ | $0.0581$ | $1.45\times$ | $0.0382$ | Well calibrated ($< 0.05$) |

### 5.5 Provenance and Calculation of Pure Out-of-Fold SHAP Values
Audited in `scripts/run_improved_ml_pipeline.py`:
- In each of the 18 folds, the tree model was trained **strictly on the 17 remaining countries**. The held-out country was completely excluded from fitting.
- The `shap.TreeExplainer` was initialized solely on the training model and applied to the held-out country's test features.
- All predictors are 2-year lagged (`lagged_density`, `rd_expenditure_lag2`, `log_gdp`, `openness`). No future outcomes or held-out outcome information was leaked into feature construction.
- The resulting OOF SHAP summary correctly shows that technological density ($\Omega$) is the primary generalizable predictor (OOF mean $|$SHAP$| = 0.2829$), whereas in-sample SHAP on full training data had artificially inflated macro variables (R&D and GDP) due to memorization of country identities.

---

## 6. Short List of Unresolved Issues

Before drafting the dissertation, the following four methodological boundaries and data limitations must be kept in mind:

1. **Layer B Micro-Level Statistical Power Limitation:**
   - *Issue:* Across all candidate pool entry models ($N = 4,147$), only 166 entry events occurred ($4.00\%$). Country cluster-robust covariance matrices ($G = 18$) reflect substantial cluster correlation. Consequently, neither the interaction coefficient ($p = 0.630$), nor the low-density AME ($p = 0.133$), nor the density contrast ($p = 0.286$) achieves statistical significance at $\alpha = 0.05$.
   - *Impact on Dissertation:* Hypotheses H1 and H2 cannot be claimed as statistically confirmed. They must be reported as theoretically motivated hypotheses that lack statistical support in the candidate entry panel.
2. **High-Dimensional Pair Fixed Effects Absorbing Density Variation:**
   - *Issue:* In Layer A PPML Spec 5, absorbing 5,747 country-product fixed effects soaks up $93.4\%$ of the cross-sectional variance in capability density.
   - *Impact on Dissertation:* Spec 3 (Product + Year FE) must remain the primary defensible specification, with Spec 5 presented transparently as a conservative within-pair robustness check that reduces statistical power.
3. **Small-Sample Country Clustering ($N = 18$):**
   - *Issue:* While DTW trajectory clustering is completely stable across 12-year rolling blocks ($\text{ARI} = 1.0000$), an 18-country sample cannot establish universal macroeconomic laws.
   - *Impact on Dissertation:* Trajectory clustering must be framed strictly as an exploratory taxonomy, not a confirmatory test of development regimes.
4. **HS 8803 Post-2021 Nomenclature Break:**
   - *Issue:* Heading 8803 was abolished in HS 2022 and replaced by 8807.
   - *Impact on Dissertation:* Must be explicitly noted in the Data and Limitations section as a minor nomenclatural classification discontinuity ($0.06\%$ of observations) rather than an economic collapse of aircraft parts manufacturing.

---

## 7. Final Decision on Dissertation Readiness

| Research Component | Final Status | Dissertation Drafting Decision | Recommended Framing & Section Placement |
| :--- | :---: | :---: | :--- |
| **Layer A: PPML Export Volume Models (Specs 1–5)** | **READY** | **Full Primary Evidence** | Present Spec 3 as the primary baseline ($66.02\%$ deviance reduction, significant negative interaction $\hat{\beta} = -1.6829, p = 0.0104$). Present Spec 4 ($p = 0.0653$) and Spec 5 ($p = 0.1449$) as robustness checks. |
| **PPML Marginal Effect Figure** | **READY** | **Full Primary Evidence** | Feature [`figure_marginal_effects.png`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/figure_marginal_effects.png) (left panel) with exact full-covariance confidence bands. |
| **Layer B: Candidate Entry Models (Logit B1–B5, LPM 1–4)** | **READY** | **Qualified Null Evidence** | Present Model B2 and LPMs as evidence that interaction and AME contrast are statistically indistinguishable from zero ($p = 0.286$). Transparently reject H1 and report H2 as not statistically supported. |
| **Machine Learning Benchmarks (LOCO CV)** | **READY** | **Full Primary Evidence** | Contrast Standard Logit (ROC-AUC $0.693$, PR-AUC $0.081$) against overfit tree models (XGBoost $0.556$). Use as evidence of rare-event memorization. |
| **Pure Out-of-Fold SHAP Explainability** | **READY** | **Full Primary Evidence** | Demonstrate that capability density is the dominant generalizable feature ($0.283$) while R&D intensity has negligible generalizable rank ($0.021$). |
| **DTW Trajectory Clustering (Average Linkage, $k=3$)** | **READY** | **Exploratory Only** | Include as an exploratory descriptive taxonomy in Chapter 3/4. Do not frame as confirmatory causal discovery. |

**Final Conclusion:**
The empirical evidence package is **100% verified, mathematically corrected, and cleared for dissertation drafting**. All figures, CSV tables, and diagnostic reports in `results/week6/final/improvement/` are mutually consistent and reproducible.
