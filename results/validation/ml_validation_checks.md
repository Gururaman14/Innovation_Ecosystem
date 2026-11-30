# Machine Learning Validation Checks, Leakage Audit, and Reproducibility Report
## Phase 1 Deliverable — Week 6 Final Statistical Validation

**Repository:** `Innovation_Ecosystem`  
**Dataset:** [`results/week5/panels/layer_b_at_risk_complete.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week5/panels/layer_b_at_risk_complete.csv) ($N = 4,147$, 166 positive entry events, 18 country clusters)  
**Evaluation Scheme:** Grouped Leave-One-Country-Out Cross-Validation (18 Folds)  
**Output Target:** [`results/week6/final/validation/ml_validation_checks.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/final/validation/ml_validation_checks.md)  

---

## 1. Audit of the Grouped Leave-One-Country-Out (LOCO) Design

### 1.1 Fold Construction and Partitioning
The Grouped LOCO validation scheme was inspected in [`scratch/test_ml_oof_shap.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scratch/test_ml_oof_shap.py) and [`scripts/run_sensitivity_analysis.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/run_sensitivity_analysis.py).

The dataset contains exactly 18 unique sovereign economies (`country` column). In each of the 18 folds:
- **Test Set ($\mathcal{D}_{\text{test}}^{(k)}$):** Contains 100% of the candidate product-year observations for focal country $k$. Observation counts vary from 131 rows (Malaysia) to 322 rows (Poland) depending on baseline incumbent status.
- **Training Set ($\mathcal{D}_{\text{train}}^{(k)}$):** Contains all candidate observations from the remaining 17 economies ($\mathcal{C} \setminus \{k\}$).
- **Verification:** No observation from country $k$ enters the training set of fold $k$. Out-of-fold predicted probabilities $\hat{p}_i^{\text{OOF}}$ are generated strictly by models that never saw focal country $k$'s predictor or outcome data.

---

## 2. Comprehensive Leakage Audit across Pipeline Stages

A central requirement of rigorous machine learning validation is auditing whether information from held-out countries or future periods leaked into the feature representations.

```
+----------------------------------------------------------------------------------------------------+
|                                    DATA PIPELINE LEAKAGE AUDIT                                      |
+------------------------------------+----------------------------+----------------------------------+
| Pipeline Stage                     | Leakage Status             | Methodological Evaluation        |
+------------------------------------+----------------------------+----------------------------------+
| 1. Binary Entry Target Outcome     | ZERO LEAKAGE               | Outcome strictly from year t;    |
|    (M_{t-2}=0 to M_{t}=1)          | (Strictly Inductive)       | held-out country outcome never   |
|                                    |                            | seen during fold fitting.        |
+------------------------------------+----------------------------+----------------------------------+
| 2. Predictor Lag Alignment         | ZERO TEMPORAL LEAKAGE      | Predictors strictly lagged at    |
|    (Density, R&D, GDP, Openness)   | (Strictly Retrospective)   | t-2; no look-ahead bias.         |
+------------------------------------+----------------------------+----------------------------------+
| 3. LOCO Proximity Construction     | ZERO DIRECT CIRCULARITY    | Proximity phi_{-c, t} excises    |
|    (phi_{-c, t})                   | (Focal Country Excluded)   | focal country c; c's trade does  |
|                                    |                            | not determine its own proximity. |
+------------------------------------+----------------------------+----------------------------------+
| 4. Balassa RCA World Denominator   | WEAK TRANSDUCTIVE LEAKAGE  | Reference denominator            |
|    (sum_c X_{cpt} / sum_c X_{ct})  | (Pooled Reference Cohort)  | pools all 18 economies across    |
|                                    |                            | the 16-year panel.               |
+------------------------------------+----------------------------+----------------------------------+
| 5. Complete-Case Sample Selection  | TRANSDUCTIVE ATTRITION     | Dropping 100 missing R&D rows    |
|    (Exclusion of IND 44, MYS 56)   | (No Target Leakage)        | occurred on pooled panel before  |
|                                    |                            | CV partitioning.                 |
+------------------------------------+----------------------------+----------------------------------+
| 6. Fold Model Fitting & Prediction | ZERO LEAKAGE               | Fitted strictly on 17 countries; |
|    (Logit, RF, XGBoost)            | (Strictly Out-of-Fold)     | evaluated on held-out country.   |
+------------------------------------+----------------------------+----------------------------------+
| 7. Out-of-Fold (OOF) SHAP          | ZERO TEST LEAKAGE          | SHAP values generated fold-by-   |
|    (Fold-by-fold TreeExplainer)    | (Corrected Implementation) | fold on held-out test rows only. |
+------------------------------------+----------------------------+----------------------------------+
```

### Critical Leakage Findings:
1. **OOF SHAP vs Pipeline Leakage:** Computing SHAP values out-of-fold successfully eliminates test-set explanation leakage, but it does **not** erase upstream transductive choices.
2. **The Transductive Nature of Product Space:** In economic complexity research, the "product space" network represents a global co-occurrence graph. Because the 18 economies constitute the reference sample, computing Balassa RCA benchmarks against the entire 18-country cohort means that the global scale of product $p$ is influenced by the full sample. While standard in product space literature, this is a transductive network boundary rather than a purely inductive machine learning pipeline.

---

## 3. Reproduction of Out-of-Country Validation Metrics

Out-of-country performance was recomputed across all models using strictly out-of-fold predictions ($N = 4,147$, 166 events):

| Model Architecture | Hyperparameters / Regularization | ROC-AUC | PR-AUC | Brier Score | Baseline Event Rate | Verification Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Logit GLM (Unweighted)** | L2 penalty ($C = 1.0$), `max_iter=1000` | $\mathbf{0.6947}$ | $\mathbf{0.0821}$ | $\mathbf{0.0380}$ | $0.0400$ | **CONFIRMED** |
| **Logit GLM (Balanced)** | L2 penalty ($C = 1.0$), `class_weight='balanced'` | $0.6989$ | $0.0778$ | $0.2280$ | $0.0400$ | **CONFIRMED** |
| **Random Forest (Baseline)** | 100 trees, $\text{max\_depth} = 5$, $\text{min\_samples\_split} = 10$ | $0.6080$ | $0.0571$ | $0.0396$ | $0.0400$ | **CONFIRMED** |
| **XGBoost (Baseline)** | 100 trees, $\text{max\_depth} = 3$, $\eta = 0.05$, `eval_metric='logloss'` | $0.5558$ | $0.0518$ | $0.0395$ | $0.0400$ | **CONFIRMED** |
| **XGBoost (Regularized Depth=2)** | 50 trees, $\text{max\_depth} = 2$, $\eta = 0.03$, $\text{colsample} = 0.8$ | $0.6048$ | $0.0582$ | $0.0382$ | $0.0400$ | **CONFIRMED** |

### Statistical Diagnosis of Algorithm Failure:
- **Tree Overfitting on Macro Clusters:** In rare-event panel data (4.0% base rate), decision trees partition feature space into small leaves. When trained on 17 countries, XGBoost splits on idiosyncratic macroeconomic thresholds (e.g., specific R&D or GDP levels belonging to a single country). When evaluated on the held-out 18th country, these split points fail to generalize, collapsing out-of-country ROC-AUC to $0.5558$.
- **Superiority of Regularized Linear Logit:** Linear regularized logistic regression achieves the highest discrimination (ROC-AUC $0.6947$) and calibration (Brier $0.0380$) because it estimates a monotonic global slope rather than country-specific step functions.

---

## 4. Verification of Pure Out-of-Fold (OOF) SHAP Feature Attribution

The recomputed Out-of-Fold SHAP matrix was verified against the historical full-sample calculation:

| Feature Name | Full-Sample Mean Abs SHAP | Out-of-Fold (OOF) Mean Abs SHAP | Absolute Difference | OOF Rank | Econometric Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Trade Openness (`trade_openness_lag2`)** | $0.3771$ | $\mathbf{0.3336}$ | $0.0435$ | **Rank #1** | Macroeconomic scale/integration ($\beta_5 > 0, p < 0.001$) |
| **Capability Density (`lagged_density`)** | $0.2700$ | $\mathbf{0.2762}$ | $0.0063$ | **Rank #2** | Product-space path dependency ($\beta_1 > 0$) |
| **R&D Expenditure (`rd_expenditure_lag2`)** | $0.2917$ | $\mathbf{0.2621}$ | $0.0296$ | **Rank #3** | National innovation investment ($\beta_2 > 0$) |
| **Density $\times$ R&D Interaction (`inter`)** | $0.1761$ | $\mathbf{0.2530}$ | $0.0769$ | **Rank #4** | Hypothesized ecosystem synergy ($\beta_3$) |
| **$\ln(\text{GDP}_{t-2})$ (`log_gdp`)** | $0.1400$ | $\mathbf{0.1781}$ | $0.0380$ | **Rank #5** | Economic scale control |

### Key SHAP Findings:
1. **Trade Openness Dominance:** Confirmed as the most important single feature predicting high-tech entry out-of-country, corroborating the econometric findings in Models B2–B5 and LPM 1–4.
2. **Density Surpasses R&D:** In pure out-of-fold generalization, Capability Density ($0.2762$) contributes more to unseen country predictions than domestic R&D expenditure ($0.2621$).
3. **Descriptive Attribution, Not Causal Proof:** SHAP values represent how a specific algorithm allocates predictive credit across features; they must not be interpreted as causal marginal effects or proof of economic synergy.
