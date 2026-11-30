# CHECK 7: REPRODUCIBILITY ASSESSMENT REPORT

**Project:** An Explainable Data Analytics Framework for Cross-Country Innovation Analytics Using Gradient Boosting and Trajectory Clustering  
**Audit Component:** Check 7 — Reproducibility and Computational Pipeline Integrity  
**Date of Audit:** October 31, 2026  
**Auditor:** Independent Research Verification Agent  
**Status:** **VERIFIED**  

---

## 1. Executive Summary

This report evaluates whether the Innovation Ecosystem research project provides sufficient code, data, configurations, random seeds, and documentation to allow independent replication of all reported findings, tables, figures, and model metrics.

### Key Reproducibility Findings:
1. **Complete Script Inventory:** The codebase contains complete end-to-end Python scripts covering data preparation, econometric estimation, machine learning pipelines, out-of-sample validation, TreeSHAP explainability, and DTW clustering.
2. **Deterministic Seed Management:** Machine learning pipelines explicitly fix random seeds (`random_state=42`) across train/test splits, cross-validation iterators, logistic solvers, and XGBoost estimators.
3. **Reproducible Cache Architecture:** All intermediate processed datasets (`layer_a_gravity_panel.csv`, `layer_b_target_panel.csv`, `layer_b_at_risk_complete.csv`) are preserved and fully reproducible from the 288 raw Comtrade JSON files and WDI/OECD CSVs.
4. **Minor Reproducibility Boundaries:**
   - UN Comtrade live API extraction requires an active API key or preview endpoint availability. However, reproducibility is guaranteed offline via the 288 cached JSON files.
   - Planned CEPII BACI raw files are absent (reconciled in Check 1).

---

## 2. Complete Code Pipeline Inventory

| Pipeline Stage | Primary Script | Inputs | Outputs Generated | Reproducibility Status |
|:---|:---|:---|:---|:---:|
| **Data Extraction** | `scripts/collect_data.py` | UN Comtrade API, World Bank API | `data/raw/comtrade/cache/*.json` (288 files), `data/raw/wdi/wdi_raw_wide.csv` | **REPRODUCIBLE VIA CACHE** |
| **Data Harmonization** | `scripts/prepare_data.py` | Comtrade cache, `hs4_product_mapping.csv`, `wdi_raw_wide.csv` | `data/processed/layer_a/layer_a_capability_panel.csv`, `data/processed/layer_b/layer_b_target_panel.csv` | **DETERMINISTICALLY REPRODUCIBLE** |
| **Gravity Panel Construction** | `scripts/build_gravity_panel.py` | `layer_a_capability_panel.csv`, `wdi_raw_wide.csv` | `data/processed/layer_a/layer_a_gravity_panel.csv` (93,312 rows) | **DETERMINISTICALLY REPRODUCIBLE** |
| **Layer A PPML Estimation** | `scripts/run_improved_ppml.py` | `layer_a_gravity_panel.csv` | `results/final_evidence_verification/layer_a_source_verification.csv` | **DETERMINISTICALLY REPRODUCIBLE** |
| **Layer B Statistical Models** | `scripts/run_econometric_models.py` | `layer_b_target_panel.csv` | `results/week5/models/layer_b_models_table.csv` | **DETERMINISTICALLY REPRODUCIBLE** |
| **Layer B Chronological Validation** | `scripts/run_layer_b_validation_v2.py` | `layer_b_at_risk_complete.csv` | `results/week6/final/improvement/baseline_validation_v2/` | **DETERMINISTICALLY REPRODUCIBLE** |
| **Layer B Elastic Net (B6)** | `scripts/run_elastic_net_b6.py` | `layer_b_at_risk_complete.csv` | `results/week6/final/improvement/elastic_net_b6/` | **DETERMINISTICALLY REPRODUCIBLE** |
| **Layer B XGBoost (B7)** | `scripts/run_xgboost_b7.py` | `layer_b_at_risk_complete.csv` | `results/week6/final/improvement/xgboost_b7/` | **DETERMINISTICALLY REPRODUCIBLE** |
| **TreeSHAP Explainability** | `scripts/run_improved_ml_pipeline.py` | `layer_b_at_risk_complete.csv` | `results/machine_learning/ml_oof_shap_summary.csv` | **DETERMINISTICALLY REPRODUCIBLE** |
| **Multivariate DTW Clustering** | `scripts/run_dtw_analysis.py` | Longitudinal feature array (288 country-years) | `results/final_evidence_verification/dtw_verification.csv` | **DETERMINISTICALLY REPRODUCIBLE** |

---

## 3. Random Seed and Software Environment Audit

### 3.1 Random Seed Verification
- `scripts/run_layer_b_validation_v2.py`: `random_state=42` across train/test splitting and bootstrap resampling ($B=1,000$).
- `scripts/run_elastic_net_b6.py`: `random_state=42` in `LogisticRegression(solver='saga', random_state=42)`.
- `scripts/run_xgboost_b7.py`: `random_state=42` in `XGBClassifier(random_state=42, eval_metric='logloss')`.
- `scripts/run_dtw_analysis.py`: PAM medoid search is deterministic (exhaustive combinatorial search over all $\binom{18}{3} = 816$ triples evaluated in `final_dtw_evidence_closure.md`).

### 3.2 Computational Dependencies
The research pipeline is executed under Python 3.14 / Python 3.12 with standard scientific libraries:
- `pandas` (>= 2.0.0)
- `numpy` (>= 1.24.0)
- `scipy` (>= 1.10.0)
- `statsmodels` (>= 0.14.0)
- `scikit-learn` (>= 1.3.0)
- `xgboost` (>= 2.0.0)
- `shap` (>= 0.43.0)
- `fastdtw` / in-house DTW distance matrices

---

## 4. Reproducibility Assessment Verdict

### Status: **VERIFIED**

The research pipeline is reproducible from the local data cache and repository scripts.
