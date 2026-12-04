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

## Data Sources and API References

This research project uses publicly available international datasets collected from official statistical organisations and international databases. The raw datasets were retrieved through public APIs or downloaded from the respective data providers and subsequently processed, harmonised and integrated into the research pipeline.

### 1. UN Comtrade – International Trade Statistics

**Data provider:** United Nations Statistics Division (UNSD)

**Data access:**  
https://comtrade.un.org/

**API documentation:**  
https://comtradedeveloper.un.org/apis

**API endpoint:**  
https://comtradeapi.un.org/public/v1/preview

**Terms and conditions:**  
https://comtradeplus.un.org/LicenseAgreement

**Research application:**

- International merchandise export records.
- Country-level and product-level export values.
- HS product classification data.
- Export specialisation and Revealed Comparative Advantage (RCA) calculations.
- Product capability and export diversification analysis.

**Implementation:** `data_collection/collect_data.py`, `data_collection/comtrade_audit.py`

### 2. World Bank – World Development Indicators (WDI)

**Data provider:** World Bank

**API endpoint:**  
https://api.worldbank.org/v2

**Data access:**  
https://data.worldbank.org/

**Terms and conditions:**  
https://www.worldbank.org/en/about/legal/terms-and-conditions

**Research application:**

- Research and Development (R&D) expenditure.
- Researchers in R&D.
- Patent applications by residents and non-residents.
- High-technology exports.
- Internet users and fixed broadband subscriptions.
- Tertiary education enrolment.
- Government education expenditure.
- Foreign Direct Investment (FDI).
- Manufacturing value added.
- GDP, population and trade-related indicators.

The indicators were retrieved using their corresponding World Bank indicator codes through the World Development Indicators API.

**Implementation:** `data_collection/collect_data.py`, `data_collection/extract_wdi.py`, `data_collection/wdi_audit.py`

### 3. OECD – Main Science and Technology Indicators (MSTI)

**Data provider:** Organisation for Economic Co-operation and Development (OECD)

**Data access:**  
https://data-explorer.oecd.org/

**SDMX API endpoint:**  
https://sdmx.oecd.org/public/rest/data/OECD.STI.STP,DSD_MSTI@DF_MSTI,1.3/

**Terms and conditions:**  
https://www.oecd.org/en/about/legal.html

**Research application:**

- Science and technology indicators.
- Research and Development statistics.
- Supplementary cross-country innovation and research expenditure information.

**Implementation:** `data_collection/extract_oecd.py`, `data_collection/alternative_sources.py`

### 4. WIPO – Intellectual Property Statistics

**Data provider:** World Intellectual Property Organization (WIPO)

**Data access:**  
https://www.wipo.int/en/web/ip-statistics

**Data information:**  
https://www.wipo.int/en/web/ip-statistics/about

**Research application:**

- Patent application statistics.
- Resident and non-resident patent application information.
- Supplementary indicators for national innovation activity.

The WIPO patent workbooks were downloaded and processed locally. They were not retrieved through a WIPO API in the current implementation.

**Implementation:** `data_collection/inspect_wipo.py`

### Data Collection and Reproducibility

The project uses Python-based extraction scripts with the `requests` library to access the relevant public APIs. Raw responses and downloaded datasets are stored locally before subsequent processing.

The collection workflow includes country-level and year-level coverage checks, data availability audits, indicator validation, and local caching where applicable.

The primary study sample covers 18 countries over the 2009–2024 period. Data availability varies by source and indicator; therefore, the final analytical datasets are subject to the coverage and harmonisation procedures documented in the research methodology.

---

## Application Setup and Database Configuration

### 1. Prerequisites

Before running the application, ensure the following are installed:

- Python 3.10 or later
- PostgreSQL
- Git

### 2. Install Dependencies

Clone the repository and install the required dependencies:

'''bash
git clone https://github.com/Gururaman14/Innovation_Ecosystem.git
cd Innovation_Ecosystem
pip install -r requirements.txt
'''

### 3. PostgreSQL Configuration

Filesystem storage is used by default. To use PostgreSQL, configure the following environment variables:

'''bash
INNOVATION_STORAGE_BACKEND=postgresql
INNOVATION_DB_HOST=localhost
INNOVATION_DB_PORT=5432
INNOVATION_DB_NAME=innovation_ecosystem
INNOVATION_DB_USER=postgres
INNOVATION_DB_PASSWORD=your_password
INNOVATION_DB_SCHEMA=research
'''

PostgreSQL requires the datasets to be imported into the configured database. The Layer A gravity panel remains filesystem-based. Database credentials are not included in the repository.

### 4. Run the Dashboard

To launch the Streamlit application:

'''bash
streamlit run dashboard/app.py
'''

The application will open in your browser.

### 5. Storage Backend

The application supports the following storage backends:

- **Filesystem:** Uses the existing project datasets and research outputs.
- **PostgreSQL:** Accesses the datasets mirrored into the configured PostgreSQL database.
- **In-memory:** Supports testing and controlled application execution.

PostgreSQL mode accesses the datasets integrated into the database. The large Layer A gravity panel remains filesystem-based and is not included in the PostgreSQL mirror.

### 6. Run Tests

To execute the automated test suite:

'''bash
python -m unittest discover -s tests
'''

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

---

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

## Week 9 - Software Architecture, Storage Integration and Testing

### Research Work

Week 9 focuses on improving the software architecture of the research platform and integrating alternative data-storage mechanisms. The application is reorganised around a common data-repository interface, allowing analytical and dashboard components to access data through interchangeable storage backends.

Filesystem, in-memory and PostgreSQL repository implementations are developed and integrated. The dashboard, decision analytics modules and policy simulator are adapted to use repository injection, while existing research outputs and analytical calculations are preserved.

Testing is expanded to verify repository behaviour, backend isolation, data-access consistency and application integration. Code hygiene and test organisation are also addressed to improve maintainability without altering research methodology.

### Files and Project Components

'''text
src/
│
├── storage/
│   ├── interface.py
│   ├── filesystem.py
│   ├── memory.py
│   └── postgresql.py
│
├── decision_analytics/
│   ├── siting_advisor.py
│   └── counterfactual_simulator.py
│
dashboard/
│
├── app.py
├── data_loader.py
└── views/
'''

### Main Development Steps

1. Introduce a common data-repository interface.
2. Implement filesystem and in-memory repository backends.
3. Implement PostgreSQL repository integration.
4. Inject repositories into decision analytics components.
5. Integrate the dashboard with backend selection.
6. Implement controlled PostgreSQL dataset importing.
7. Validate database data parity against source datasets.
8. Add backend isolation and error-handling tests.
9. Reorganise larger test modules.
10. Simplify code and remove unnecessary comments and docstrings.
11. Run regression tests and verify frozen research artifacts.

### Main Outputs

- Common data-repository abstraction.
- Filesystem repository.
- In-memory repository.
- PostgreSQL repository.
- Dashboard backend selection.
- PostgreSQL data-import mechanism.
- Repository-injected decision analytics modules.
- Expanded automated regression testing.
- Verified storage integration and data parity.
- Protected research outputs and datasets.

---

## Week 10 - Functional Readiness, Documentation and Code Freeze

### Research Work

Week 10 focuses on evaluating the research platform as a complete analytical application rather than continuing structural development.

A functional readiness audit is conducted to assess dashboard usability, decision analytics presentation, data consistency, navigation, error handling and delivery requirements. The audit identifies practical deficiencies affecting the usability and reproducibility of the research platform.

The remaining delivery documentation is prepared, including installation instructions, application startup procedures, test execution instructions and backend configuration details. Only confirmed and meaningful deficiencies are addressed before the application enters code freeze.

### Files and Project Components

'''text
dashboard/
│
└── app.py

Project documentation and configuration:

├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── run_pipeline.py
'''

### Main Development Steps

1. Conduct a functional readiness audit of all dashboard views.
2. Review dashboard navigation and analytical presentation.
3. Evaluate the Enterprise Siting Advisor.
4. Evaluate the R&D Policy Simulator.
5. Review the Decision Analytics and Innovation Trajectories views.
6. Verify that displayed analytical metrics correspond to the existing research outputs.
7. Review error handling and storage backend limitations.
8. Identify delivery documentation gaps.
9. Prepare README installation instructions.
10. Document dashboard startup and test execution.
11. Document filesystem and PostgreSQL configuration.
12. Resolve only confirmed high-priority or meaningful usability issues.
13. Run regression tests and verify frozen research hashes.
14. Establish the final code checkpoint.

### Main Outputs

- Functional readiness audit.
- Dashboard usability assessment.
- Decision analytics usability assessment.
- Delivery and configuration documentation.
- Installation and startup instructions.
- Backend configuration guidance.
- Final regression verification.
- Protected research artifact verification.
- Final software checkpoint.
- Code freeze preparation.

---

## Week 11 - Final Research Validation, Reproducibility and Academic Delivery

### Research Work

Week 11 focuses on the final validation of the research project, verification of analytical results and preparation for academic submission and demonstration.

The completed analytical pipeline and interactive research platform are reviewed against the research objectives, hypotheses and methodological specifications. The final research outputs, predictive evaluation, econometric findings, trajectory analysis and dashboard interpretation are checked for consistency with the documented methodology.

The software development phase is formally closed following the completed architecture integration, testing, functional readiness assessment and documentation work. The project is prepared for dissertation writing, academic presentation and portfolio demonstration, with further software changes restricted to critical issues identified during final verification.

### Files and Project Components

'''text
Project:
│
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── run_pipeline.py
│
├── dashboard/
│   └── app.py
│
├── results/
│
├── artifacts/
│
├── src/
│
└── tests/
'''

### Main Development Steps

1. Review the final research objectives and hypotheses against the implemented analyses.
2. Verify the consistency of the reported econometric results with the final model outputs.
3. Review predictive modelling performance and validation methodology.
4. Review TreeSHAP interpretations and their limitations.
5. Review the DTW trajectory clustering results and interpretations.
6. Verify the final analytical figures and tables intended for dissertation reporting.
7. Confirm the project installation, PostgreSQL configuration and reproducibility instructions.
8. Verify the dashboard startup and demonstration procedure.
9. Confirm the automated test execution procedure.
10. Review the completed research platform and its analytical limitations.
11. Organise the findings, tables and figures for dissertation writing.
12. Prepare a demonstration narrative explaining the research methodology, analytical pipeline and platform functionality.
13. Prepare the final research presentation and portfolio materials.
14. Record the final software checkpoint and development closure.

### Main Outputs

- Final research validation.
- Verified analytical results and interpretations.
- Reviewed econometric and predictive modelling findings.
- Final TreeSHAP and DTW interpretation.
- Dissertation-ready tables and figures.
- Reproducibility and execution documentation.
- Final research platform demonstration.
- Academic presentation materials.
- Portfolio-ready project documentation.
- Software development closure and code freeze.