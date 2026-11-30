# National Innovation Ecosystems and High-Tech Exports

## Research Questions and Objectives

### Main Research Question

Does national R&D spending help countries enter brand-new high-technology products where they lack prior manufacturing experience (distance-bridging), or is R&D primarily associated with entering products related to their existing capabilities (adjacent reinforcement)?

### Research Hypotheses

- **H1 - Adjacent Reinforcement:** The positive association between R&D intensity and high-tech product entry is stronger at higher levels of capability density.
- **H2 - Distance Bridging:** R&D intensity remains positively associated with high-tech product entry, even at lower levels of capability density.

### Research Objectives

1. Construct a harmonised database covering 324 HS-4 manufacturing products across 18 economies from 2009 to 2024, including 24 selected high-technology products.
2. Measure export specialisation and product relationships using Revealed Comparative Advantage (RCA), Product Space proximity and Leave-One-Country-Out (LOCO) capability density.
3. Examine export values and high-tech product entry using Poisson Pseudo-Maximum Likelihood (PPML), logistic regression and Firth-penalised logistic regression.
4. Develop and evaluate predictive models using Elastic Net, Random Forest and XGBoost, with TreeSHAP for model interpretation.
5. Analyse similarities in national innovation trajectories using Dynamic Time Warping (DTW) clustering.
6. Integrate the analytical results into an interactive Streamlit platform for visualisation, country comparisons and exploratory decision scenarios.

---

## Weekly Research Development and Code Structure

Each week represents a major stage of the research, together with the corresponding Python files and analytical tasks.

### Week 1 - Data Collection and Source Auditing

**Research Work**

The first week focuses on collecting international trade and national innovation data. UN Comtrade records and macroeconomic indicators are examined to establish a consistent research sample of 18 countries covering 2009–2024.

The work also includes selecting the country cohort, examining data availability, checking indicator coverage and identifying alternative sources for missing observations.

**Files and Scripts**

'''text
data_collection/
│
├── collect_data.py
├── extract_wdi.py
├── extract_oecd.py
├── inspect_wipo.py
├── comtrade_audit.py
├── wdi_audit.py
├── country_selection.py
├── coverage_check.py
├── final_source_audit.py
├── master_source_coverage.py
└── alternative_sources.py
'''

**Main Outputs**

- UN Comtrade country-year trade records and cached JSON files.
- World Bank WDI indicators.
- OECD R&D expenditure series and supplementary indicator checks.
- Country selection and source coverage audit reports.
- Harmonised metadata and product classification references.

### Week 2 - Data Preparation and Panel Construction

**Research Work**

The second week focuses on cleaning, harmonising and integrating the collected datasets. The 324-product reference universe and 24 high-technology target products are prepared for the two analytical layers.

National R&D and macroeconomic indicators are aligned with country-year observations. The product-level panels are constructed, and the two-year lag structure is applied to prepare the product-entry dataset.

**Files and Scripts**

'''text
data_preparation/
│
├── prepare_data.py
├── build_panel.py
├── build_gravity_panel.py
├── gap_analysis.py
└── merge_oecd.py
'''

**Main Outputs**

- Balanced Layer A manufacturing product panel.
- Layer B high-technology target product panel.
- Two-year lagged product-entry transition panel.
- Continuous export-value gravity panel.
- Missingness and data coverage reports.

### Week 3 - Product Space and Capability Analysis

**Research Work**

The third week focuses on measuring national export capabilities and relationships between products.

Balassa Revealed Comparative Advantage (RCA) is calculated to identify product specialisation. Product proximity is estimated using the Leave-One-Country-Out (LOCO) approach, followed by capability-density calculations for the selected high-technology products.

These measures are used to represent the relationship between existing productive capabilities and potential entry into new products.

**Files and Scripts**

'''text
capability_analysis/
│
└── capability_analysis.py
'''

**Main Outputs**

- RCA measurements for the 324-product reference universe.
- Binary export capability indicators.
- LOCO product proximity matrices.
- Capability-density measurements for the target products.
- Product Space and capability analysis outputs.

### Week 4 - Econometric Modelling

**Research Work**

The fourth week focuses on estimating the main econometric models.

Layer A examines continuous export values using PPML with alternative fixed-effects specifications. Layer B examines high-technology product entry using standard logistic regression and Firth-penalised logistic regression.

The interaction between R&D intensity and capability density is examined to evaluate the two research hypotheses. Additional model specifications are used for comparison and robustness.

**Files and Scripts**

'''text
econometric_models/
│
├── run_entry_models.py
├── run_ppml_gravity.py
├── run_econometric_models_baseline.py
├── estimate_hdfe_ppml.py
└── test_lpm_models.py
'''

**Main Outputs**

- Product-entry logistic regression results.
- Firth-penalised logistic regression results.
- PPML export-value model estimates.
- Fixed-effects specification comparisons.
- Marginal-effects and interaction analysis.

### Week 5 - Robustness, Sensitivity and Validation

**Research Work**

The fifth week focuses on examining the stability of the empirical findings under alternative modelling assumptions.

Sensitivity checks include alternative RCA thresholds, different lag structures and alternative capability-density specifications. Statistical inference is also examined using wild cluster bootstrap procedures where applicable.

The data and model outputs are checked against the expected sample sizes and research specifications.

**Files and Scripts**

'''text
sensitivity_analysis/
│
├── run_sensitivity_analysis.py
└── run_capability_measure_sensitivity.py

validation/
│
└── validate_results.py
'''

**Main Outputs**

- RCA threshold sensitivity comparisons.
- Lag-length sensitivity results.
- Alternative capability-density comparisons.
- Wild cluster bootstrap results.
- Dataset and empirical output validation reports.

### Week 6 - Predictive Machine Learning

**Research Work**

The sixth week focuses on developing predictive models to compare the ability of different algorithms to identify high-technology product-entry events.

Elastic Net, Random Forest and XGBoost are evaluated using chronological and cross-country validation approaches. Nested cross-validation is used for model tuning and threshold selection, with attention to information leakage and class imbalance.

**Files and Scripts**

'''text
machine_learning/
│
├── run_ml_pipeline.py
├── run_nested_ml.py
└── evaluate_accuracy_metrics.py
'''

**Main Outputs**

- Elastic Net predictive results.
- Random Forest predictive results.
- XGBoost predictive results.
- Chronological holdout and LOCO validation results.
- Out-of-fold predictions and performance metrics.
- Threshold comparisons and decision-rule diagnostics.

### Week 7 - Explainability, Trajectory Clustering and Visualisation

**Research Work**

The seventh week focuses on interpreting predictive model outputs and examining similarities in national innovation trajectories.

TreeSHAP is used to examine the relative contributions of model features. Dynamic Time Warping is applied to compare the development trajectories of capability density, R&D intensity and high-tech export breadth across the 18 economies.

The resulting analysis is also prepared for presentation through research figures and visual summaries.

**Files and Scripts**

'''text
trajectory_clustering/
│
└── run_trajectory_clustering.py

visualization/
│
├── generate_marginal_effects_figure.py
├── generate_ml_figures.py
└── generate_data_quality_reports.py
'''

**Main Outputs**

- Out-of-fold TreeSHAP feature contributions.
- Country-level innovation trajectory distances.
- DTW hierarchical clustering and country assignments.
- Cluster stability analysis.
- Marginal-effects figures.
- Predictive performance and calibration figures.
- Data quality visualisations.

### Week 8 - Interactive Platform and Final Integration

**Research Work**

The eighth week focuses on integrating the research outputs into an interactive Streamlit application.

The platform brings together the econometric results, predictive analysis, feature explanations and trajectory clustering. It provides country and product comparisons, an Enterprise Siting Advisor, a Policy and R&D Simulator and threshold-based decision analytics.

The final stage also includes checking the reproducibility of the analytical pipeline, validating the application configuration and preparing the project documentation.

**Files and Project Components**

'''text
dashboard/
│
└── app.py

Project configuration and execution:
│
├── config.py
├── requirements.txt
├── README.md
├── run_pipeline.py
├── Dockerfile
└── docker-compose.yml
'''

**Main Outputs**

- Integrated Streamlit research platform.
- Country and product comparison interface.
- Enterprise Siting Advisor.
- Policy and R&D Simulator.
- Interactive threshold and decision analytics.
- Reproducible execution pipeline.
- Final project documentation and validation records.

---

