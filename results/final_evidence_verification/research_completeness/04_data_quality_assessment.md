# CHECK 4: DATA QUALITY AND CLEANLINESS ASSESSMENT

**Project:** An Explainable Data Analytics Framework for Cross-Country Innovation Analytics Using Gradient Boosting and Trajectory Clustering  
**Audit Component:** Check 4 — Data Quality and Cleanliness Assessment  
**Date of Audit:** October 31, 2026  
**Auditor:** Independent Research Verification Agent  
**Status:** **VERIFIED**  

---

## 1. Executive Summary

This report provides a systematic empirical audit of the quality, integrity, and cleanliness of all production datasets used in the Innovation Ecosystem research project.

Every finding is formally classified under one of five designated categories:
1. **Verified Clean:** Clean data meeting full empirical integrity standards.
2. **Acceptable by Research Design:** Intentional methodological choices justified by economic theory and econometric requirements.
3. **Requires Explanation:** Characteristics that appear anomalous at first glance but have sound mathematical explanations.
4. **Potential Issue:** Data limitations that require transparency in dissertation reporting.
5. **Unable to Verify:** Assertions lacking source-level code or data proof.

---

## 2. Comprehensive Data Quality Findings Matrix

| Dimension / Check | Empirical Evidence & Verified Findings | Category Classification | Methodological Rationale & Impact |
|:---|:---|:---:|:---|
| **Missing Values (Pre-Filtering)** | 11,664 lag boundary rows in Layer A (2009–2010); 864 lag boundary rows in Layer B; 1,944 rows in MYS (Layer A); 100 rows in MYS/IND (Layer B). | **Acceptable by Research Design** | Strict 2-year lag structure requires dropping initial boundary years; complete-case filtering removes unobserved R&D periods. |
| **Missing Values (Post-Filtering)** | 0 missing values across all active covariates in Layer A (79,704 rows) and Layer B (4,147 rows). | **Verified Clean** | Complete-case estimation samples are 100% complete across all modeled variables. |
| **Duplicate Observations** | Zero duplicate rows across `(country, year, product_code)` in `layer_a_gravity_panel.csv` (93,312 rows) and `layer_b_target_panel.csv` (6,912 rows). | **Verified Clean** | Verified via `assert gravity_df.duplicated(subset=['country', 'year', 'product_code']).sum() == 0` (`build_gravity_panel.py`, line 110). |
| **Duplicate Panel Keys** | Primary keys `(country, year, product_code)` are strictly unique across all production panels. | **Verified Clean** | Ensures panel integrity and prevents inflated degrees of freedom. |
| **Invalid Identifiers** | All 18 country codes conform to ISO-3166-1 alpha-3; all product codes conform to 4-digit numeric HS4 formatting (zero-padded to 4 digits). | **Verified Clean** | Verified in `scripts/prepare_data.py` (lines 91–92). |
| **Negative Trade Values** | Exactly 0 negative values across all 93,312 rows of `export_value_usd`. Minimum observed value is `0.0`. | **Verified Clean** | Confirms absence of erroneous accounting adjustments or return flows. |
| **Zero Trade Values** | Exactly 3,797 zero-trade rows retained in Layer A Specs 1–4 (4.76%); 2,631 zero-trade rows in Spec 5 (3.35%). Explicitly tagged as `CONFIRMED_ZERO`. | **Acceptable by Research Design** | PPML estimator naturally handles zeros via exponential mean function without requiring ad-hoc $\ln(Y + 1)$ shifts. |
| **Infinite Values** | Zero infinite (`inf` or `-inf`) values across all modeled covariates in Layer A and Layer B. | **Verified Clean** | Verified across all numerical columns in both panels. |
| **Unit Consistency** | Export values in nominal USD; GDP in nominal USD; R&D in % of GDP; Trade Openness in % of GDP. | **Verified Clean** | Consistent scale alignment across all cross-sectional units. |
| **Temporal Discontinuity (HS 8803)** | HS 8803 ("Aircraft parts") reports zero/missing trade post-2021 due to WCO HS2022 reclassification into HS 8807. | **Requires Explanation** | 54 transition opportunities dropped (18 countries $\times$ 3 years) because HS 8803 ceased to exist in the updated nomenclature. |
| **Separated Groups in Spec 5** | 85 country-product pairs report strictly zero trade across all 14 years ($N=1,166$ rows dropped in Spec 5). | **Requires Explanation** | Necessary mathematical property of PPML fixed effects: pairs with zero total exports have non-convergent fixed effects ($-\infty$). |
| **Zero Event Stratum (Brazil)** | Brazil experienced 0 product entries across 319 at-risk observations; dropped in Model B5 conditional logit ($N=3,828$). | **Requires Explanation** | Necessary mathematical property of conditional logit: zero-variance groups contribute 0 to the score function. |
| **R&D Coverage Gaps (MYS, IND)** | Malaysia missing R&D data for 2011–2015, 2017 (56 rows in B); India missing R&D for 2019–2024 (44 rows in B). | **Potential Issue** | Results for Malaysia and India in Layer B reflect subset periods; complete-case analysis prevents imputation artifacts but reduces temporal continuity. |
| **Outlier Handling (Macro Covariates)** | GDP log-transformed (`log_gdp`); Singapore and Ireland exhibit high trade openness (>100% of GDP). | **Acceptable by Research Design** | Log-transformation normalizes GDP distribution; openness reflects genuine entrepôt and multinational supply-chain realities. |

---

## 3. Deep Dive into Special Quality Dimensions

### 3.1 Zero-Trade Treatment and PPML Robustness
In traditional gravity literature, zero-trade flows were frequently handled by either:
1. Truncating zero observations (causing severe sample selection bias).
2. Adding an arbitrary positive constant (e.g., $\ln(Export + 1)$), which introduces severe bias dependent on the scale of trade units.

In this project, zero trades are explicitly retained and modeled using Poisson Pseudo-Maximum Likelihood (PPML):
$$\mathbb{E}[Y_{ipt} \mid X_{ipt}] = \exp\left(X_{ipt}'\beta\right)$$
- Exactly **3,797 zero-trade observations** are retained in Specs 1–4.
- Zero trades represent **4.76%** of the 79,704 estimation observations.
- In Spec 5 (Country-Product Pair FE), **2,631 zero observations** are retained, while 1,166 observations belonging to 85 completely zero pairs are legitimately dropped.
- **Classification:** **Verified Clean** / **Acceptable by Research Design**.

### 3.2 Product Nomenclature Discontinuity: HS 8803
The Harmonized System is updated by the World Customs Organization every 5 years. In the 2022 edition (HS 2022), heading `HS 8803` ("Parts of goods of heading 8801 or 8802 - Aircraft parts") was deleted, and its sub-components were consolidated into a new heading, `HS 8807` ("Aircraft; parts of goods of heading 8801, 8802 or 8806").
- In `scripts/build_panel.py`, this discontinuity was identified and handled transparently:
  ```python
  # HS 8803 ceased to exist in HS 2022 nomenclature
  inactive_hs = (df["product_code"] == "8803") & (df["year"] >= 2022)
  df = df[~inactive_hs]
  ```
- Exactly **54 observations** ($18 \text{ countries} \times 3 \text{ years (2022, 2023, 2024)}$) were dropped.
- **Classification:** **Acceptable by Research Design** (prevents artificial structural zero misinterpretation).

---

## 4. Overall Cleanliness Verdict

### Status: **VERIFIED**

The production datasets are free of duplicate records, invalid keys, negative trade flows, and unhandled infinite values. All data reductions and filtering steps are mathematically and methodologically defensible.
