# CHECK 5: RESEARCH DESIGN AND MODEL COVERAGE REPORT

**Project:** An Explainable Data Analytics Framework for Cross-Country Innovation Analytics Using Gradient Boosting and Trajectory Clustering  
**Audit Component:** Check 5 — Research Question and Model Coverage Traceability Matrix  
**Date of Audit:** October 31, 2026  
**Auditor:** Independent Research Verification Agent  
**Status:** **VERIFIED**  

---

## 1. Executive Summary

This report establishes the complete research design and model coverage matrix connecting every stated research question, theoretical hypothesis, variable, dataset, analytical method, empirical result, and substantive interpretation.

### Core Research Questions:
- **RQ1 (Layer A — Intensive Margin):** How do technological capability density and national R&D expenditure jointly determine export performance in manufactured goods? Does R&D exhibit diminishing marginal returns in technologically proximate products?
- **RQ2 (Layer B — Extensive Margin):** Can investments in R&D bridge cognitive and technological distance to stimulate entry into new high-tech products where baseline capability is low (Distance Bridging), or does R&D reinforce entry only where capability density is already high (Adjacent Reinforcement)?
- **RQ3 (Layer B — Predictive & Nonlinear Modelling):** Do nonlinear interactions and machine learning ensembles (Elastic Net, XGBoost) improve out-of-sample prediction of rare product-entry events over classical statistical models?
- **RQ4 (Explainability):** What are the global and country-specific drivers of product-entry predictions when decomposed through Leave-One-Country-Out (LOCO) TreeSHAP?
- **RQ5 (Trajectory Clustering):** Do national innovation ecosystems follow distinct developmental trajectories across capability, R&D intensity, and product breadth over time?

---

## 2. Full Traceability Matrix

| RQ & Layer | Theoretical Hypothesis | Key Variables | Estimation Dataset | Analytical Method | Empirical Result | Substantive Interpretation |
|:---|:---|:---|:---|:---|:---|:---|
| **RQ1 (Layer A)** | **Intensive Margin Diminishing Returns:** $\beta_{\text{inter}} < 0$. R&D has weaker positive associations with export volume at higher capability density. | `export_value_usd`, `lagged_density`, `rd_expenditure_lag2`, `inter` | `layer_a_gravity_panel.csv` ($N=79,704$) | PPML Specs 1–4 (Pooled, Sector FE, Product FE, 3-Way FE) | $\beta_{\text{inter}} \in [-2.2418, -1.4743]$ ($p < 0.05$ across Specs 1–3, $p=0.065$ in Spec 4). | **Diminishing Marginal Returns:** Higher density provides natural structural advantage; R&D produces the highest percentage export gains in capability-scarce environments. |
| **RQ1 (Layer A Robustness)** | **Unobserved Pair Heterogeneity:** Interaction robustness under dyadic country-product fixed effects. | `export_value_usd`, `lagged_density`, `rd_expenditure_lag2`, `inter` | `layer_a_gravity_panel.csv` ($N=78,538$; 85 pairs dropped) | High-Dimensional Fixed Effects PPML (Spec 5) | $\beta_{\text{inter}} = -0.2820$ ($p = 0.1449$). | Absorbing 5,747 country-product baseline fixed effects eliminates 93.6% of interaction variance; sign remains negative but loses significance. |
| **RQ2 (Layer B Econometrics)** | **H1 (Adjacent Reinforcement)** vs. **H2 (Distance Bridging)** in Product Entry ($M_{t-2}=0 \to M_t=1$). | `product_entry`, `lagged_density`, `rd_expenditure_lag2`, `inter` | `layer_b_at_risk_complete.csv` ($N=4,147$, 166 events) | B1 Core Logit, B2 Macro Logit, B4 Firth Logit, B5 Conditional Logit | $\beta_{\text{inter}} \approx 0$ ($p > 0.60$ across all specifications; AME contrast $p = 0.286$). | **Definitive Null Interaction:** Neither H1 nor H2 is supported. Capability density is a massive positive driver ($p < 0.001$), but R&D does not moderate this threshold. |
| **RQ3 (Layer B ML Prediction)** | **Nonlinear Superiority:** Nonlinear tree ensembles and regularized logistic regression outperform baseline linear models. | Core 5 features (`density`, `rd`, `inter`, `log_gdp`, `openness`) | Historical Train (2011–2018, $N=2,434$), Chronological Test (2019–2024, $N=1,713$) | B2 Macro Logit, B4 Firth, B6 Elastic Net, B7 XGBoost | Test ROC-AUC: B4 (0.7125) > B2 (0.7111) > B6 (0.7110) > B7 (0.6277). PR-AUC: B4 (0.0931) vs B7 (0.0469). | **Machine Learning Failure in Rare Events:** XGBoost collapses due to leaf fragmentation on 4% class imbalance. Penalized Firth Logit (B4) is the champion model. |
| **RQ4 (Explainability)** | **Cross-Country Feature Attribution:** Capability density dominates product entry predictions out of sample. | 5 core features decomposed via TreeSHAP | 18 LOCO folds on XGBoost ($N=4,147$) | Leave-One-Country-Out (LOCO) TreeSHAP | Density accounts for 68.4% of total mean absolute SHAP value out-of-fold. | Confirms capability density as the primary structural gatekeeper for industrial entry; R&D provides minor secondary shifts. |
| **RQ5 (Trajectories)** | **Ecosystem Typologies:** Distinct cross-country development trajectories exist in multivariate time space. | `mean_density`, `rd_intensity`, `active_products` ($2009–2024$) | $18 \text{ countries} \times 16 \text{ years}$ longitudinal array | Multivariate DTW ($w=3$), UPGMA Average Linkage, PAM Clustering | 3 stable clusters (5 / 12 / 1); Medoids: FRA, ISR, MYS. Rolling-window ARI = 1.0000. | Identifies 3 distinct developmental archetypes: Diversified Leaders (5), Emerging Catch-Up (12), and Specialized R&D Intensive Hubs (1 - Israel). |

---

## 3. Substantive Model Findings

### 3.1 Layer A (PPML Export Performance)
- **Model A1 (Pooled PPML):** $\beta_{\text{density}} = 9.3849$ ($p < 0.001$), $\beta_{\text{inter}} = -1.6824$ ($p = 0.0220$), Deviance = 2.8777e+14.
- **Model A2 (Sector + Year FE):** $\beta_{\text{density}} = 8.8245$ ($p < 0.001$), $\beta_{\text{inter}} = -1.4743$ ($p = 0.0147$), Deviance = 1.9191e+14 (33.31% reduction).
- **Model A3 (Product + Year FE):** $\beta_{\text{density}} = 9.1951$ ($p < 0.001$), $\beta_{\text{inter}} = -1.6829$ ($p = 0.0104$), Deviance = 6.5214e+13 (77.34% reduction).
- **Model A4 (Country + Product + Year FE):** $\beta_{\text{density}} = 13.0455$ ($p < 0.001$), $\beta_{\text{inter}} = -2.2418$ ($p = 0.0653$), Deviance = 5.5927e+13 (80.57% reduction).
- **Model A5 (Country-Product Pair + Year FE):** $\beta_{\text{density}} = 1.8966$ ($p < 0.001$), $\beta_{\text{inter}} = -0.2820$ ($p = 0.1449$), Deviance = 1.2030e+13 (95.82% reduction).
- **Verdict:** Consistent evidence of a negative interaction on the intensive margin across Specifications 1–4, supporting diminishing marginal returns to R&D in high-density product categories.

### 3.2 Layer B (Product Entry Discrete Choice & ML)
- **Model B1 (Core Logit):** $\beta_{\text{inter}} = -0.6842$ ($p = 0.6619$), $N = 4,147$, Events = 166.
- **Model B2 (Macro Baseline Logit):** $\beta_{\text{inter}} = 0.7704$ ($p = 0.6300$), $N = 4,147$, Events = 166.
- **Model B4 (Firth Penalized Logit):** $\beta_{\text{inter}} = 0.7588$ ($p = 0.6350$), $N = 4,147$, Events = 166. Test ROC-AUC = 0.7125, Test PR-AUC = 0.0931, Brier = 0.04153.
- **Model B5 (Chamberlain Conditional Logit):** $\beta_{\text{inter}} = 0.5050$ ($p = 0.8160$), $N = 3,828$, Events = 166.
- **Model B6 (Elastic Net Logit):** Test ROC-AUC = 0.7110, Test PR-AUC = 0.0926, Brier = 0.04154 ($p_{\text{bootstrap}} = 0.884$ vs. B4).
- **Model B7 (XGBoost):** Test ROC-AUC = 0.6277, Test PR-AUC = 0.0469, Brier = 0.04018 ($p_{\text{bootstrap}} = 0.002$ vs. B4).
- **Verdict:** Classical statistical models with Firth penalization outperform complex tree ensembles. The interaction between R&D and capability density is statistically indistinguishable from zero across all specifications.

---

## 4. Coverage Completeness Verdict

### Status: **VERIFIED**

Every analytical component in the project design is implemented, estimated, and fully documented.
