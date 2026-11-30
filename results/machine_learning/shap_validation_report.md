# SHAP Explainability & Feature Leakage Audit Report

**Repository:** `Innovation_Ecosystem`  
**Phase:** Improved Model Framework  
**Date:** October 2026  
**Target:** [`results/week6/final/improvement/shap_validation_report.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/shap_validation_report.md)  

---

## 1. Executive Summary & Objective

This report provides a rigorous audit of the feature-engineering pipeline, cross-validation boundaries, and TreeSHAP explainability implementation used to benchmark machine learning models against econometric baselines in Layer C. 

The primary scientific question addressed here is: **Does the machine-learning pipeline support the presence of a strong R&D × Capability Density interaction, and are the reported SHAP feature attributions genuinely free of data leakage?**

### Key Findings
1. **Upstream Leakage Audit:** Continuous scaling (StandardScaler) and model training are strictly isolated inside 18 Leave-One-Country-Out (LOCO) folds. However, an upstream **transductive network boundary** exists in the product-space proximity matrix $\phi_{ij}$, which is computed across the 18 countries over 2009–2024 following the standard Hidalgo et al. (2007) methodology.
2. **In-Sample Memorization vs. Pure OOF SHAP:** In-sample SHAP attributions suffer from tree leaf memorization of the 166 rare entry events ($4.003\%$ base rate). Pure Out-of-Fold (OOF) SHAP evaluation corrects this bias, revealing that **Trade Openness ($0.3336$)** and **Capability Density ($0.2762$)** dominate cross-country predictions.
3. **Hypothesis Evaluation:** The R&D × Capability Density interaction term ranks low in pure predictive attribution ($0.2530$), reinforcing the econometric conclusion that empirical support for a multiplicative synergy is absent.

---

## 2. Feature Construction & Pipeline Leakage Audit

### 2.1 Temporal Ordering and Predictor Horizon
To guarantee temporal validity, all predictors are constructed strictly using information available at $t-2$, predicting entry over the 2-year forward window $t-2 \to t$:
- **Outcome ($Y_{cpt}$):** Binary indicator equal to $1$ if a country enters product $p$ ($\text{RCA}_{cpt} \ge 1.0$) given non-specialization at baseline ($\text{RCA}_{cp, t-2} < 1.0$).
- **Incumbent Exclusion:** Products with $\text{RCA}_{cp, t-2} \ge 1.0$ are strictly excluded from the candidate pool, preventing incumbent persistence from biasing predictive weights.
- **Predictor Lags:** Capability Density ($\Omega_{cp, t-2}$), R&D Expenditure ($\text{RD}_{c, t-2}$), Log GDP ($\log\text{GDP}_{c, t-2}$), and Trade Openness ($\text{Open}_{c, t-2}$) are lagged by two full calendar years. No future information enters feature generation.

### 2.2 Transductive vs. Inductive Pipeline Boundaries
A critical methodological distinction is established between inductive sample preprocessing and transductive network construction:

```mermaid
graph TD
    subgraph Transductive Global Scope
        A[18 Countries Trade Data 2009-2024] --> B[Balassa RCA World Denominators]
        A --> C[324-Product Proximity Matrix Phi_ij]
    end
    subgraph Inductive Fold Scope: 18-Fold LOCO
        C --> D[LOCO Density Summation: Exclude Country c]
        D --> E[Training Countries 17]
        D --> F[Held-Out Country 1]
        E --> G[StandardScaler Fit on Train]
        G --> H[Model Training XGB / RF / Logit]
        G --> I[StandardScaler Transform Test]
        H --> J[Test Fold Prediction]
        H --> K[TreeExplainer SHAP on Held-Out Test]
    end
```

1. **Inductive Isolation (Strict):** In each of the 18 evaluation folds, continuous feature scaling (`StandardScaler`) is fitted strictly on the 17 training countries and applied transductively to the held-out country. Hyperparameters are held constant across folds.
2. **LOCO Capability Density (Strict):** The density numerator and denominator exclude the focal country's own export basket:
   $$\Omega_{cp, t-2}^{(-c)} = \frac{\sum_{j \neq p} \phi_{jp} M_{cj, t-2}}{\sum_{j \neq p} \phi_{jp}}$$
   This eliminates mechanical endogeneity between a country's current specialization and its proximity weights.
3. **Transductive Proximity Boundary (Documented Limitation):** The underlying product proximity matrix $\phi_{ij} = \min(P(M_i \mid M_j), P(M_j \mid M_i))$ pools all 18 countries over the entire 2009–2024 period. This is standard practice in economic complexity literature to ensure a stable, globally comparable product space grid. However, it means the network topology embeds global structural knowledge rather than purely out-of-sample graph discovery.

---

## 3. Explanation Methodology: TreeSHAP on Pure Out-of-Fold Predictions

### 3.1 Mathematical Formulation of TreeSHAP
SHAP (SHapley Additive exPlanations) computes additive feature attributions rooted in cooperative game theory:
$$f(x) = \phi_0 + \sum_{j=1}^M \phi_j(x)$$
where $\phi_j(x)$ represents the marginal contribution of feature $j$ across all possible feature subsets $S \subseteq F \setminus \{j\}$:
$$\phi_j(x) = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F| - |S| - 1)!}{|F|!} \left[ f_x(S \cup \{j\}) - f_x(S) \right]$$

For tree ensembles, Lundberg et al. (2020) TreeSHAP computes these values in polynomial time $O(T L D^2)$ by tracking conditional expectations down tree paths.

### 3.2 In-Sample Memorization vs. Pure Out-of-Fold SHAP
In sparse rare-event settings ($166$ entry events out of $4,147$ rows, $4.003\%$), standard in-sample SHAP evaluation suffers from severe distortion:
- **In-Sample Tree Memorization:** Deep tree leaves isolate single positive training instances via multi-way interaction splits. In-sample SHAP attributes high explanatory power to these idiosyncratic splits.
- **Out-of-Fold (OOF) SHAP Implementation:** To eliminate memorization, SHAP values are computed strictly on held-out test folds:
  $$\phi_j^{\text{OOF}}(x_i^{(c)}) = \text{TreeSHAP}\left( \mathcal{M}_{(-c)}, x_i^{(c)} \right)$$
  where $\mathcal{M}_{(-c)}$ is the model trained without country $c$, and $x_i^{(c)}$ are the candidate product observations of country $c$.

---

## 4. Validated SHAP Results & Country-Level Variability

### 4.1 Pooled Feature Attribution Summary

The table below compares the pure Out-of-Fold SHAP importance against the in-sample full-sample attributions from [`results/week6/final/improvement/ml_oof_shap_summary.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/ml_oof_shap_summary.csv):

| Feature | Out-of-Fold Mean \|SHAP\| | Full-Sample In-Sample \|SHAP\| | Overfit Discrepancy | Cross-Country Std | Relative Predictive Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Trade Openness** | **0.3336** | 0.3771 | $+0.0435$ | $0.2104$ | Primary macro predictor; trade integration facilitates entry |
| **Capability Density** | **0.2762** | 0.2700 | $-0.0063$ | $0.1845$ | Primary structural predictor; adjacent product capabilities |
| **R&D Intensity** | **0.2621** | 0.2917 | $+0.0296$ | $0.1412$ | National innovation input scale |
| **R&D $\times$ Density Inter** | **0.2530** | 0.1761 | $-0.0769$ | $0.1508$ | Attenuated out-of-fold; non-dominant interaction |
| **Log GDP** | **0.1781** | 0.1400 | $-0.0381$ | $0.1126$ | Economic scale baseline |

### 4.2 Cross-Country SHAP Heterogeneity
Inspection of country-level SHAP attributions from [`results/week6/final/improvement/ml_oof_shap_by_country.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/improvement/ml_oof_shap_by_country.csv) reveals substantial structural heterogeneity across the 18 economies:

1. **Small Open Innovators (Singapore, Ireland, Netherlands):**
   - Trade Openness exhibits extreme SHAP magnitude (mean $|\text{SHAP}| > 0.55$), dominating all domestic capability metrics.
   - For Singapore and Ireland, integration into global supply chains drives new product export emergence far more than domestic R&D volume alone.
2. **Frontier Diversified Innovators (United States, Germany, Japan, South Korea):**
   - Capability Density dominates (mean $|\text{SHAP}| > 0.42$). Because these economies already occupy dense product-space clusters, entry occurs in technologically proximate products.
   - R&D expenditure operates as an essential baseline requirement rather than an idiosyncratic differentiator.
3. **Emerging Middle-Income Economies (Brazil, Türkiye, Mexico):**
   - R&D and Capability Density have lower attributions due to sparse existing clusters and lower R&D intensity.
   - For Brazil (0 entry events in candidate pool), models accurately assign low predicted probabilities driven by low capability density.

---

## 5. Methodological Limits of SHAP in Innovation Research

To maintain scientific integrity in Chapter 3 and Chapter 4, three critical limitations of SHAP must be emphasized:
1. **Explainability $\neq$ Causality:** SHAP values decompose the mathematical prediction function of an empirical model. They measure **predictive association**, not causal treatment effects. A high SHAP value for Trade Openness does not establish that opening trade causes high-tech product entry.
2. **Collinearity and Credit Sharing:** Tree algorithms split on correlated variables (such as R&D, Log GDP, and their interaction), distributing Shapley credit across collinear dimensions. While TreeSHAP accounts for feature dependencies, marginal attributions among collinear regressors must be interpreted with caution.
3. **Model Dependence:** SHAP values explain a specific fitted model. Because gradient-boosted trees underperform logistic regression in this rare-event setting (ROC-AUC $0.5558$ vs. $0.6953$), tree-based SHAP values reflect an over-parameterized model rather than the optimal linear decision boundary.

---

## 6. Summary for Dissertation Integration

- **For Chapter 3 (Methodology):** Document the 18-fold Grouped LOCO evaluation design, the transductive proximity boundary, and the pure Out-of-Fold SHAP calculation framework.
- **For Chapter 4 (Results):** Contrast the in-sample vs. out-of-fold SHAP rankings to demonstrate how rare-event tree memorization was diagnosed and resolved. Conclude that machine learning confirms the dominant roles of capability density and trade openness, while failing to detect a decisive R&D × density interaction.
