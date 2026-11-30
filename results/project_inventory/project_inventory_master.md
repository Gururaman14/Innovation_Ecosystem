# Master Project Inventory & Comprehensive Research Audit
## Phase 0: Complete Historical Reconstruction, Evidence Collection, and Current-State Audit

**Working Dissertation Title:** *An Explainable Data Analytics Framework for Cross-Country Innovation Analytics Using Gradient Boosting and Trajectory Clustering*  
**Working Domain Title:** *National Innovation Ecosystems and High-Technology Product Exports: A Product Space Analysis of 18 Economies (2009–2024)*  
**Repository:** `Innovation_Ecosystem` (MSc Data Analytics Research Project)  
**Date of Audit:** October 25, 2026  
**Auditor:** Autonomous Senior Research & Econometric Audit Subagent (Antigravity)  
**Execution Mandate:** Strictly Read-Only Audit; Zero Data/Code Modifications; Evidence-Backed Verification  

---

## 1. Executive Summary & Audit Mandate

This document provides a definitive, evidence-based master inventory of the `Innovation_Ecosystem` research repository. It establishes an uncompromised ground-truth record of the data architecture, network engineering, econometric specifications, sensitivity analyses, machine learning diagnostics, and chapter drafts created through Weeks 1–6 of the project.

In accordance with strict research integrity standards:
- **Zero modification rule:** No existing files, datasets, model runs, parameters, thresholds, or hypothesis statements were altered during this audit.
- **Evidence-based verification:** Every numerical parameter, sample count, standard error, p-value, and test statistic reported below was directly retrieved and verified from saved artifacts, execution logs, and inspected source scripts.
- **Independence from narrative claims:** Wherever previous textual summaries or coding agent assertions diverged from the underlying code or generated CSV tables, the exact code implementation is documented as ground truth, and the textual discrepancy is formally cataloged.

All six Phase 0 deliverables have been generated and archived in [`results/project_inventory/`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/project_inventory/):
1. [`project_inventory_master.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/project_inventory/project_inventory_master.md) (This Master Report)
2. [`artifact_inventory.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/project_inventory/artifact_inventory.csv) (Complete 164-item file register)
3. [`model_inventory.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/project_inventory/model_inventory.csv) (Catalog of all 12 parametric econometric and ML models)
4. [`sensitivity_inventory.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/project_inventory/sensitivity_inventory.csv) (Catalog of all 20 robustness experiments)
5. [`data_flow_inventory.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/project_inventory/data_flow_inventory.csv) (18-stage data pipeline and sample attrition flow)
6. [`open_questions.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/project_inventory/open_questions.md) (Discrepancy and open decisions register)

---

## 2. Research Identity and Approved Scope

### 2.1 Scope Parameters Verified Against Project Metadata
The research design was reconstructed from [`README.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/README.md), [`chapter_2_final_submitted_1600.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/chapter_2_final_submitted_1600.md), [`data/metadata/country_list.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/metadata/country_list.csv), [`data/metadata/hs4_product_mapping.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/metadata/hs4_product_mapping.csv), and [`data/metadata/indicator_dictionary.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/metadata/indicator_dictionary.csv):

- **Study Cohort (18 Sovereign Economies):**
  - *Advanced Technological Frontier (10):* United States (USA), Germany (DEU), Japan (JPN), France (FRA), United Kingdom (GBR), South Korea (KOR), Singapore (SGP), Israel (ISR), Netherlands (NLD), Ireland (IRL).  
    *(Note: Authoritative metadata in `country_list.csv` confirms Ireland replaced Sweden (SWE) during initial design due to pharmaceutical/ICT cluster relevance; Ireland is the 10th advanced economy, not a 19th country).*
  - *Emerging & Industrializing Leaders (8):* China (CHN), India (IND), Brazil (BRA), Mexico (MEX), Poland (POL), Czechia (CZE), Türkiye (TUR), Malaysia (MYS).
- **Temporal Horizon:** 2009–2024 (16 annual periods).
- **Panel Architecture:** Multi-level panel ($Country \times Product \times Year$).
- **Layer A Network Universe:** 324 Harmonized System 4-digit (HS-4) manufacturing products across 18 economies over 16 years, yielding a balanced Cartesian grid of $18 \times 16 \times 324 = 93,312$ structural observations.
- **Layer B High-Tech Entry Pool:** 24 target high-technology products across 18 economies over 16 years, yielding a balanced Cartesian grid of $18 \times 16 \times 24 = 6,912$ structural observations.
- **Industrial Sector Groupings (7 Sectors, Exactly 24 Products):**
  Recovered from [`data/metadata/hs4_product_mapping.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/metadata/hs4_product_mapping.csv):
  1. *Scientific and Medical Instruments (6 products):* HS 9018, 9026, 9027, 9030, 9031, 9032.
  2. *Computers and Electronics (4 products):* HS 8471, 8473, 8541, 8542.
  3. *Electrical Machinery (4 products):* HS 8504, 8536, 8537, 8543.
  4. *Advanced Industrial Machinery (3 products):* HS 8456, 8457, 8486.
  5. *Telecommunications and Electronics (3 products):* HS 8517, 8525, 8529.
  6. *Aerospace (2 products):* HS 8802, 8803.
  7. *Pharmaceuticals (2 products):* HS 3002, 3004.  
  *(Audit Resolution: Reconciles an interim documentation typo in Week 6 where instruments was reported as 5 and aerospace as 3; the metadata and underlying panels strictly contain 6 instrument products and 2 aerospace products).*

### 2.2 Data Source Integration: Implemented vs Planned
- **Implemented in Empirical Pipeline:**
  1. *UN Comtrade v1 API:* Ingested bilateral and multilateral customs declarations (HS-2012 / H4 classification). Exactly 288 country-year payloads ($18 \times 16$) are cached locally in [`data/raw/comtrade/cache/`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/raw/comtrade/cache/).
  2. *World Bank World Development Indicators (WDI):* Ingested via API and archived in [`data/raw/wdi/wdi_raw_wide.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/raw/wdi/wdi_raw_wide.csv). Used for total merchandise exports (`TX.VAL.MRCH.CD.WT`), R&D expenditure (% GDP, `GB.XPD.RSDV.GD.ZS`), GDP current USD (`NY.GDP.MKTP.CD`), trade openness (% GDP, `NE.TRD.GNFS.ZS`), manufacturing value added (`NV.IND.MANF.ZS`), tertiary enrolment (`SE.TER.ENRR`), resident patent applications (`IP.PAT.RESD`), and researchers in R&D (`SP.POP.SCIE.RD.P6`).
- **Explored / Audited but Not Integrated into Baseline Models:**
  - *WIPO Patents:* Raw files exist in `data/raw/wipo/`, but patent indicators were retrieved via WDI API.
  - *OECD MSTI:* Raw extraction in `data/raw/oecd/oecd_msti_raw.csv` exists, but was abandoned because non-OECD partners (China, India, Brazil, Malaysia) had structural gaps.
  - *CEPII BACI, Global Innovation Index (GII), Taiwan:* Cataloged in `data/audit/sources/` during Phase 1 scoping, but not utilized in final econometric estimation.

### 2.3 Approved Hypotheses and Operational Formulation
A critical historical discrepancy exists across project documents regarding hypothesis numbering:
- **Proposal & Chapter 2 Formulation ([`chapter_2_final_submitted_1600.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/chapter_2_final_submitted_1600.md)):**
  - *Hypothesis 1 (Adjacent Reinforcement):* The statistical association between national R&D expenditure and high-tech product entry is stronger at high baseline capability density ($\beta_{\text{inter}} > 0$). Domestic R&D reinforces accumulated local capabilities.
  - *Hypothesis 2 (Compensatory / Distance-Bridging):* National R&D expenditure remains positively associated with product entry even at low baseline capability density ($\beta_{\text{rd}} > 0, \beta_{\text{inter}} \le 0$). R&D enables economies to leap into distant product spaces.
- **Econometric Script Formulation ([`scripts/run_econometric_models.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/run_econometric_models.py)):**
  - *Hypothesis 1 (Capability Primacy):* $\beta_{\text{density}} > 0$. Capability density main effect is positive.
  - *Hypothesis 2 (Ecosystem Synergy):* $\beta_{\text{inter}} > 0$. R&D $\times$ density interaction term is positive.

*Audit Requirement:* The dissertation must explicitly distinguish the **main effect of capability density** ($\beta_1$, accumulated path dependency) from the **interaction effect** ($\beta_3$, ecosystem synergy / reinforcement) and avoid conflating them under a single label.

---

## 3. Data Provenance and Panel Construction Pipeline

The data pipeline progresses from raw API queries to estimation datasets through 18 verified stages, fully documented in [`results/project_inventory/data_flow_inventory.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/project_inventory/data_flow_inventory.csv).

```
[288 Comtrade Raw JSONs]  +  [World Bank WDI Wide CSV]
          |                           |
          +------------+--------------+
                       |
                       v
         [Layer A Cartesian Grid: 93,312 rows]
         (18 countries x 16 years x 324 products)
                       |
         +-------------+-------------+
         |                           |
         v                           v
[Layer A PPML Panel]       [Layer B Grid: 6,912 rows]
(79,704 estimation obs;     (18 countries x 16 years x 24 products)
 3,797 retained zeros;                   |
 2011-2024 window)                       v
                            [Lag Boundary: -864 rows (2009-2010)]
                                         |
                                         v
                            [HS 8803 Break: -54 rows (post-2021 NaN)]
                                         |
                                         v
                            [Observed Transitions: 5,994 rows, 173 events]
                                         |
                                         v
                            [Incumbents Excluded: -1,747 rows (M_{t-2}=1)]
                                         |
                                         v
                            [At-Risk Candidate Pool: 4,247 rows, 173 events]
                                         |
                                         v
                            [Missing Lagged R&D: -100 rows (IND 44, MYS 56)]
                                         |
                                         v
                            [Complete-Case Baseline: 4,147 obs, 166 events]
                            (Entry Rate: 4.003%, Window: 2011-2024)
```

### 3.1 Sample Attrition Flow (Layer B)
Recovered directly from [`results/week5/panels/sample_flow_summary.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week5/panels/sample_flow_summary.csv):
1. **Total Structural Grid:** 6,912 rows ($18 \text{ countries} \times 16 \text{ years} \times 24 \text{ products}$).
2. **Lag Boundary Rows (2009–2010):** 864 rows dropped because 2-year predictor history ($t-2$) is unobserved.
3. **Inactive HS Nomenclature Break (HS 8803):** 54 rows preserved as NaN (3 post-break years $\times$ 18 countries).
4. **Observed 2-Year Transition Pool:** 5,994 rows; 173 positive entry events (2.886% overall transition rate).
5. **Baseline Incumbent Exclusion ($M_{t-2} = 1$):** 1,747 rows excluded. These represent country-products that already had comparative advantage at $t-2$; they are ineligible for *new* entry.
6. **At-Risk Candidate Population ($M_{t-2} = 0$):** 4,247 rows; 173 positive entry events (4.073% candidate entry rate).
7. **Complete-Case Baseline Estimation Sample (Model B2):** 4,147 rows; 166 positive entry events (4.003% baseline entry rate).

### 3.2 Audit of the 100 Missing Candidate Observations
Inspection of [`results/week5/panels/layer_b_at_risk_panel.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week5/panels/layer_b_at_risk_panel.csv) confirms that exactly 100 candidate rows are excluded due to missing `rd_expenditure_lag2`. Exactly 0 rows are missing density, GDP, openness, or the entry outcome:
- **India (IND): 44 rows** (22 products in 2023, 22 products in 2024). Associated with 3 positive entry events.
- **Malaysia (MYS): 56 rows** (13 products in 2015, 13 products in 2019, 15 products in 2021, 15 products in 2023). Associated with 4 positive entry events.
- **Source Verification:** In [`data/raw/wdi/wdi_raw_wide.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/data/raw/wdi/wdi_raw_wide.csv), India has `NaN` for R&D in 2021 and 2022 (which lag into 2023 and 2024). Malaysia has `NaN` for R&D in 2013, 2017, 2019, and 2021 (which lag into 2015, 2019, 2021, and 2023). These are genuine source data gaps in World Bank WDI, not merge failures or coding errors.

---

## 4. RCA, Capability, and Product-Space Methodology

Recovered from [`scripts/capability_analysis.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/capability_analysis.py):

### 4.1 Balassa Revealed Comparative Advantage (RCA)
$$RCA_{cpt} = \frac{X_{cpt} / X_{ct}}{\sum_{c'} X_{c'pt} / \sum_{c'} X_{c't}}$$
- **Export Values ($X_{cpt}$):** Customs export values in current USD from UN Comtrade. Confirmed zero exports are evaluated as $X_{cpt} = 0.0$, yielding $RCA = 0.0$. Missing customs declarations are evaluated as `NaN`.
- **National Denominator ($X_{ct}$):** Total national merchandise exports from World Bank WDI (`TX.VAL.MRCH.CD.WT`). Using total merchandise exports avoids denominator truncation bias from the 324-product reference set.
- **World/Sample Denominator:** $\sum_{c'} X_{c'pt}$ is summed over the 18-economy cohort for product $p$ in year $t$; $\sum_{c'} X_{c't}$ is the grand total merchandise exports across all 18 economies in year $t$.

### 4.2 Binary Capability Matrix ($M_{cpt}$)
$$M_{cpt} = \begin{cases} 1.0 & \text{if } RCA_{cpt} \ge \tau \\ 0.0 & \text{if } RCA_{cpt} < \tau \\ \text{NaN} & \text{if } RCA_{cpt} \text{ is unobserved/NaN} \end{cases}$$
Baseline threshold $\tau = 1.0$. Sensitivity analyses evaluate $\tau \in \{0.8, 1.2\}$.

### 4.3 Leave-One-Country-Out (LOCO) Proximity ($\phi_{p,p',-c,t}$)
To eliminate mechanical endogeneity where a large economy's co-specialization drives its own proximity metric, the proximity matrix is computed separately for each focal country $c$ by excluding country $c$ from the reference matrix:
$$\phi_{p,p',-c,t} = \frac{\sum_{c' \neq c} M_{c'pt} M_{c'p't}}{\max\left(\sum_{c' \neq c} M_{c'pt}, \; \sum_{c' \neq c} M_{c'p't}\right)}$$
Diagonal elements are set to $\phi_{p,p,-c,t} = 1.0$. Proximities are bounded in $[0.0, 1.0]$.  
*Temporal Verification:* Proximity is calculated **annually** for each year $t$ using the active 17 peer countries in that year.

### 4.4 Capability Density ($\Omega_{cpt}$)
$$\Omega_{cpt} = \frac{\sum_{p' \neq p} M_{cp't} \, \phi_{p,p',-c,t}}{\sum_{p' \neq p} \phi_{p,p',-c,t}}$$
Density represents the proximity-weighted fraction of technologically connected capabilities possessed by country $c$ around product $p$, summed across all $p' \neq p$ in the 324-product universe.

### 4.5 Discrete High-Tech Product Entry ($E_{cpt}$)
$$E_{cpt} = \begin{cases} 1.0 & \text{if } M_{cp, t-2} = 0.0 \text{ and } M_{cpt} = 1.0 \\ 0.0 & \text{if } M_{cp, t-2} = 0.0 \text{ and } M_{cpt} = 0.0 \\ \text{NaN} & \text{if } M_{cp, t-2} = 1.0 \text{ (Incumbent)} \text{ or } M \text{ is NaN} \end{cases}$$

### 4.6 Treatment of the HS 8803 Nomenclature Break
Under the World Customs Organization HS-2022 nomenclature update, heading HS 8803 (Aircraft parts) was deleted and replaced by 8807. In [`scripts/prepare_data.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/prepare_data.py), all 54 post-2021 records ($18 \text{ countries} \times 3 \text{ years}$) are preserved as unobserved/missing (`NaN`) rather than zero trade. Consequently, $RCA$, capability, and entry are evaluated as `NaN`. This correctly prevents false non-entry or artificial capability collapse.

---

## 5. Layer A: Export-Value PPML Models

Recovered from [`scripts/run_econometric_models.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/run_econometric_models.py) and [`results/week5/models/layer_a_ppml_table.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week5/models/layer_a_ppml_table.csv):

$$\mathbb{E}[Y_{cpt} \mid \mathbf{X}] = \exp\left( \beta_0 + \beta_1 \Omega_{cp, t-2} + \beta_2 \text{RD}_{c, t-2} + \beta_3 (\Omega \times \text{RD})_{cp, t-2} + \beta_4 \ln(\text{GDP}_{c, t-2}) + \beta_5 \text{Openness}_{c, t-2} + \mathbf{D}'\boldsymbol{\gamma} \right)$$

### 5.1 Layer A Numerical Results
- **Estimation Sample:** 79,704 complete observations across 14 years (2011–2024).
- **Zero-Export Treatment:** 3,797 zero-export rows retained without logarithmic transformation bias.
- **Covariance Matrix:** Clustered at the **Country level ($G=18$)** in both specifications.

| Variable / Parameter | Model A1: Pooled PPML | Model A2: Two-Way FE PPML |
| :--- | :---: | :---: |
| **Intercept ($\beta_0$)** | $+4.3347^{**}$ (SE 1.9243, $p = 0.0243$) | $+5.1977^{***}$ (SE 1.9632, $p = 0.0081$) |
| **Capability Density ($\Omega_{t-2}$, $\beta_1$)** | $+9.3849^{***}$ (SE 2.0060, $p < 0.0001$) | $+8.8245^{***}$ (SE 1.4853, $p < 0.0001$) |
| **R&D Expenditure (% GDP$_{t-2}$, $\beta_2$)** | $+0.3695$ (SE 0.3446, $p = 0.2837$) | $+0.3089$ (SE 0.3184, $p = 0.3319$) |
| **Density $\times$ R&D Interaction ($\beta_3$)** | $\mathbf{-1.6824^{**}}$ (SE 0.7345, $p = 0.0220$) | $\mathbf{-1.4743^{**}}$ (SE 0.6046, $p = 0.0147$) |
| **$\ln(\text{GDP}_{t-2})$ ($\beta_4$)** | $+0.4726^{***}$ (SE 0.0684, $p < 0.0001$) | $+0.4626^{***}$ (SE 0.0687, $p < 0.0001$) |
| **Trade Openness (% GDP$_{t-2}$, $\beta_5$)** | $+0.0053^{***}$ (SE 0.0011, $p < 0.0001$) | $+0.0051^{***}$ (SE 0.0011, $p < 0.0001$) |
| **Sector Fixed Effects** | No | **Yes (6 dummy variables)** |
| **Year Fixed Effects** | No | **Yes (13 dummy variables)** |
| **Country-Product Fixed Effects** | No | **No (Discrepancy in previous text)** |
| **Clustering Level** | Country ($G=18$) | Country ($G=18$) |
| **Observations ($N$)** | 79,704 | 79,704 |
| **Zero Export Observations** | 3,797 | 3,797 |
| **Deviance** | $2.88 \times 10^{14}$ | $1.92 \times 10^{14}$ |

### 5.2 Critical Methodological Clarification for Layer A
1. **Specification Ground Truth:** Model A2 includes **Sector Fixed Effects** (6 dummies) and **Year Fixed Effects** (13 dummies). It does **not** include 5,832 country-product fixed effects as previously stated in narrative notes. Standard errors are clustered at the country level ($G=18$).
2. **Substantive Interpretation:** The interaction term in Layer A is **statistically significant and negative** ($\beta_3 = -1.4743, p = 0.0147$). This indicates that for established continuous export volumes, the proportional return to R&D expenditure diminishes as capability density rises (diminishing marginal returns in core dense clusters). This contrasts directly with the discrete entry models in Layer B.

---

## 6. Layer B: High-Tech Product-Entry Models

Recovered from [`scripts/run_econometric_models.py`](file:///c:/Users/tngur\Desktop\modules\sem2\rp\Innovation_Ecosystem\scripts\run_econometric_models.py), [`results/week5/models/layer_b_models_table.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week5/models/layer_b_models_table.csv), and [`results/week5/hypothesis_tests/conditional_ame_table.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week5/hypothesis_tests/conditional_ame_table.csv):

$$\text{logit}(\Pr(E_{cpt} = 1 \mid \mathbf{X})) = \beta_0 + \beta_1 \Omega_{cp, t-2} + \beta_2 \text{RD}_{c, t-2} + \beta_3 (\Omega \times \text{RD})_{cp, t-2} + \beta_4 \ln(\text{GDP}_{c, t-2}) + \beta_5 \text{Openness}_{c, t-2} + \mathbf{D}'\boldsymbol{\gamma}$$

### 6.1 Layer B Numerical Results (Models B1–B5)
- **Baseline Sample (B1–B4):** 4,147 complete-case at-risk observations; 166 positive entry events (4.003% entry rate).
- **Conditional Logit Sample (B5):** 3,828 observations; 166 positive entry events across 17 conditioned countries (Brazil dropped: 319 candidate obs, 0 events).

| Variable / Parameter | Model B1 (Core) | Model B2 (Macro Baseline) | Model B3 (Two-Way FE) | Model B4 (Firth Penalized) | Model B5 (Cond. Logit) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Intercept ($\beta_0$)** | $-4.6554^{***}$ (1.0181) | $+2.9062$ (3.7769) | $+2.4018$ (4.2665) | $+2.8917$ (2.8247) | — |
| **Capability Density ($\Omega_{t-2}$, $\beta_1$)** | $+2.5606$ (4.0544) | $+1.8779$ (3.5209) | $+2.2952$ (3.2566) | $+1.8107$ (2.5627) | $+9.0206^{*}$ (5.0720) |
| *p-value ($\beta_1$)* | $0.5276$ | $0.5938$ | $0.4810$ | $0.4798$ | $\mathbf{0.0753}$ |
| **R&D Expenditure ($\beta_2$)** | $+0.5633$ (0.3683) | $+0.2821$ (0.3728) | $+0.3100$ (0.4043) | $+0.2768$ (0.2437) | $-0.1177$ (0.5643) |
| *p-value ($\beta_2$)* | $0.1261$ | $0.4493$ | $0.4433$ | $0.2560$ | $0.8348$ |
| **Density $\times$ R&D ($\beta_3$)** | $-0.6842$ (1.5648) | $\mathbf{+0.7704}$ (1.5991) | $+0.7363$ (1.6806) | $+0.7937$ (1.0384) | $+0.4463$ (1.9185) |
| *p-value ($\beta_3$)* | $0.6619$ | $\mathbf{0.6300}$ | $0.6613$ | $0.4446$ | $0.8160$ |
| *95% Confidence Interval ($\beta_3$)* | $[-3.7512, +2.3828]$ | $[-2.3638, +3.9045]$ | $[-2.5576, +4.0302]$ | $[-1.2415, +2.8289]$ | $[-3.3139, +4.2065]$ |
| **$\ln(\text{GDP}_{t-2})$ ($\beta_4$)** | — | $-0.2906^{**}$ (0.1150) | $-0.3291^{***}$ (0.1243) | $-0.2890^{***}$ (0.0956) | — |
| **Trade Openness ($\beta_5$)** | — | $+0.0039^{***}$ (0.0009) | $+0.0041^{***}$ (0.0010) | $+0.0039^{***}$ (0.0011) | $+0.0138^{**}$ (0.0064) |
| **Product Fixed Effects** | No | No | Yes (23 dummies) | No | No |
| **Year Fixed Effects** | No | No | Yes (13 dummies) | No | No |
| **Country Fixed Effects** | No | No | No | No | Conditioned (17) |
| **Covariance Estimator** | Cluster (Country) | Cluster (Country) | Cluster (Country) | Jeffreys Prior Info | Conditional MLE |
| **Observations ($N$)** | 4,147 | 4,147 | 4,147 | 4,147 | 3,828 |
| **Positive Entry Events** | 166 | 166 | 166 | 166 | 166 |
| **Log-Likelihood** | $-672.5$ | $-651.3$ | $-619.5$ | Penalized | $-591.8$ |
| **AIC** | $1353.1$ | $1314.5$ | $1323.0$ | — | — |

### 6.2 Conditional Average Marginal Effects (AME) of R&D across Density Support
In nonlinear logit models, the sign and magnitude of the interaction coefficient ($\beta_3$) do not equal the marginal interaction effect. The Average Marginal Effect of R&D conditional on capability density was evaluated across the empirical density grid:

| Capability Density ($\Omega$) | Sample Percentile | AME of R&D | Standard Error (Delta) | 95% Confidence Interval | $z$-statistic | $p$-value | Empirical Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.05** | 0.1st | $+0.0061$ | $0.0060$ | $[-0.0057, +0.0179]$ | $1.010$ | $0.3126$ | Supported |
| **0.10** | **9.5th** | $\mathbf{+0.0081}$ | $\mathbf{0.0054}$ | $\mathbf{[-0.0025, +0.0186]}$ | $\mathbf{1.504}$ | $\mathbf{0.1325}$ | **Supported** |
| **0.20** | 37.4th | $+0.0137$ | $0.0025$ | $[+0.0089, +0.0185]$ | $5.575$ | $< 0.0001$ | Supported |
| **0.30** | 76.5th | $+0.0222$ | $0.0056$ | $[+0.0113, +0.0331]$ | $3.979$ | $< 0.0001$ | Supported |
| **0.40** | 89.8th | $+0.0343$ | $0.0176$ | $[-0.0002, +0.0688]$ | $1.949$ | $0.0513$ | Supported |
| **0.50** | **99.1st** | $\mathbf{+0.0504}$ | $\mathbf{0.0346}$ | $\mathbf{[-0.0173, +0.1182]}$ | $\mathbf{1.460}$ | $\mathbf{0.1444}$ | **Supported (Upper Tail)** |
| **0.60** | 100.0th | $+0.0705$ | $0.0549$ | $[-0.0371, +0.1780]$ | $1.284$ | $0.1990$ | Extrapolation |

- **Marginal Effect Contrast ($\Delta = \text{AME}_{\Omega=0.50} - \text{AME}_{\Omega=0.10}$):**  
  $$\Delta = +0.0504 - (+0.0081) = \mathbf{+0.0423}, \quad \text{SE} = 0.0397, \quad z = 1.067, \quad \mathbf{p = 0.2860}$$
- **Statistical Conclusion:** The contrast between high-density and low-density entry probabilities is statistically indistinguishable from zero ($p = 0.286$). The data provide no empirical support for Hypothesis 1 (Adjacent Reinforcement) or Hypothesis 2 (Compensatory Leapfrogging).

---

## 7. Week 6 Sensitivity and Robustness Inventory

All 20 sensitivity models executed during Week 6 are cataloged in [`results/project_inventory/sensitivity_inventory.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/project_inventory/sensitivity_inventory.csv).

```
========================================================================================================================
Summary of Layer B Sensitivity Analyses: Point Estimates and Interaction Inference
========================================================================================================================
Specification                   N      Events  Rate(%)   Inter Coef (SE)        p-value   AME Contrast   Contrast p
------------------------------------------------------------------------------------------------------------------------
Model B2 Baseline (RCA 1.0)     4,147  166     4.00%     +0.7704 (1.5991)       0.6300    +0.0423        0.2860
Outcome Threshold RCA 0.8       3,680  194     5.27%     -2.2358 (1.5039)       0.1371    -0.0501        0.3829
Outcome Threshold RCA 1.2       4,426  128     2.89%     -1.5550 (1.2917)       0.2287    -0.0146        0.4366
Dual Threshold RCA 0.8          3,680  194     5.27%     -1.3361 (1.3731)       0.3305    -0.0181        0.5817
Dual Threshold RCA 1.2          4,426  128     2.89%     -0.7573 (1.6160)       0.6393    +0.0034        0.9206
Density-Only Threshold 0.8      4,147  166     4.00%     +0.5268 (1.4043)       0.7075    +0.0209        0.3970
Density-Only Threshold 1.2      4,147  166     4.00%     +0.8617 (1.8506)       0.6415    +0.0740 [!]    0.2508
Lag 1 Horizon Scaling (Full)    4,393  126     2.87%     -0.0950 (1.8297)       0.9586    +0.0172        0.6423
Lag 1 Horizon Scaling (Common)  3,774  106     2.81%     -0.0559 (2.0465)       0.9782    +0.0175        0.6570
Lag 2 Baseline (Common 2012-24) 3,838  153     3.99%     +0.7542 (1.7400)       0.6647    +0.0411        0.3164
Lag 3 Horizon Scaling (Full/Com)3,868  177     4.58%     -0.4894 (1.3989)       0.7264    +0.0182        0.6103
Lag 1 Fixed Timing (Full)       4,099  162     3.95%     +0.8009 (1.3838)       0.5627    +0.0453        0.1948
Lag 1 Fixed Timing (Common)     3,790  149     3.93%     +0.8654 (1.5271)       0.5709    +0.0461        0.1967
Lag 3 Fixed Timing (Full/Com)   3,860  151     3.91%     +0.7160 (1.6173)       0.6580    +0.0421        0.2579
Wild Cluster Bootstrap (Webb)   4,147  166     4.00%     +0.7704 (Score: 0.484) 0.6547    —              —
+ Manufacturing Value Added     4,132  166     4.02%     +0.4905 (1.4581)       0.7365    +0.0362        0.3422
+ Tertiary Enrolment            3,811  151     3.96%     +0.9422 (1.4915)       0.5276    +0.0482        0.1785
+ Resident Patents (log)        3,751  144     3.84%     +1.3540 (1.8289)       0.4591    +0.0500        0.1780
+ Researchers in R&D            3,499  137     3.92%     +2.1864 (1.4166)       0.1227    +0.0720        0.0864
+ Combined Core Ecosystem       3,434  131     3.82%     +1.4960 (1.7495)       0.3925    +0.0551        0.0962
========================================================================================================================
[!] Note: In Density-Only Threshold 1.2, maximum observed density is 0.4722; evaluation at 0.50 is an extrapolation.
```

### 7.1 Key Takeaways across All Sensitivity Checks
1. **Pervasive Statistical Insignificance:** The interaction term is nonsignificant across all 19 Layer B sensitivity specifications ($p \in [0.1227, 0.9782]$).
2. **Wild Cluster Bootstrap Invariance:** With only 18 country clusters, conventional Wald standard errors could be downward-biased. The Webb 6-point wild cluster score bootstrap ($B = 999$) yielded $p = 0.6547$ (conventional $p = 0.6300$), confirming that nonsignificance is not an artifact of asymptotic cluster under-coverage.
3. **Horizon Sensitivity:** When the transition window is scaled with the lag (Approach A), the interaction coefficient flips from positive at $t-2$ ($+0.7704$) to negative at $t-1$ ($-0.0950$) and $t-3$ ($-0.4894$). When the outcome is fixed to 2 years and only predictor timing changes (Approach B), the coefficient remains stable ($+0.7160$ to $+0.8654$).

---

## 8. Machine Learning, SHAP, and Trajectory-Clustering Status

Recovered from [`scripts/run_sensitivity_analysis.py`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/scripts/run_sensitivity_analysis.py), [`results/week6/ml_diagnostic_benchmarks.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/ml_diagnostic_benchmarks.csv), and [`results/week6/ml_feature_importance.csv`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/ml_feature_importance.csv):

### 8.1 Grouped Leave-One-Country-Out (18-Fold) Validation
Models were trained on 17 countries and tested on the single held-out country, iterating over all 18 countries:

| Machine Learning Model | Validation Scheme | ROC-AUC | PR-AUC | Brier Score | Baseline Entry Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Logit GLM (L2 Regularized)** | Grouped LOCO-CV (18 Folds) | $\mathbf{0.6947}$ | $\mathbf{0.0821}$ | $\mathbf{0.0380}$ | $0.0400$ ($4.0\%$) |
| **Random Forest (100 trees, depth 5)** | Grouped LOCO-CV (18 Folds) | $0.6080$ | $0.0571$ | $0.0396$ | $0.0400$ ($4.0\%$) |
| **XGBoost (100 trees, depth 3, lr 0.05)** | Grouped LOCO-CV (18 Folds) | $0.5558$ | $0.0518$ | $0.0395$ | $0.0400$ ($4.0\%$) |

- **Substantive Finding:** Tree-based algorithms severely underperform simple linear logistic regression out-of-country. In an extreme rare-event setting (4.0% positive class) with strong macroeconomic clustering, flexible decision trees overfit to country-specific noise, yielding an out-of-country ROC-AUC of only $0.5558$ (barely above random guessing at $0.50$).

### 8.2 SHAP Global Feature Importance
Computed using `shap.TreeExplainer` on an XGBoost model fitted to the full dataset ($N=4,147$):

| Feature Name | Mean Absolute SHAP Value | XGBoost Feature Weight |
| :--- | :---: | :---: |
| **Trade Openness (`trade_openness_lag2`)** | $\mathbf{0.3771}$ | $0.2681$ |
| **R&D Expenditure (`rd_expenditure_lag2`)** | $\mathbf{0.2917}$ | $0.2561$ |
| **Capability Density (`lagged_density`)** | $\mathbf{0.2700}$ | $0.1557$ |
| **Density $\times$ R&D Interaction (`inter`)** | $\mathbf{0.1761}$ | $0.1559$ |
| **$\ln(\text{GDP})$ (`log_gdp`)** | $\mathbf{0.1400}$ | $0.1642$ |

### 8.3 Machine Learning Implementation Boundaries & Leakage Audit
1. **Fold-Level Separation:** Training and testing sets were strictly partitioned by country identifier in the cross-validation loop. Out-of-fold predicted probabilities (`oof_preds`) were generated without test-country outcome exposure.
2. **Upstream Preprocessing:** Balassa RCA world denominators ($\sum_c X_{cpt}$) and the full 324-product universe were constructed on the pooled 18-country dataset before the CV loop. LOCO density excised the focal country $c$ from proximity $\phi_{-c}$, but the overall product co-occurrence network utilized the remaining 17 countries pooled.
3. **Full-Sample SHAP Explainer:** SHAP values were generated on the full dataset ($N=4,147$) rather than averaged across out-of-fold models. They provide descriptive feature attribution for the fitted model, not out-of-sample causal effects.

### 8.4 Definitive Status of Dynamic Time Warping (DTW) Trajectory Clustering
- **Audit Verification:** An exhaustive repository search confirms that **zero lines of code exist for Dynamic Time Warping (DTW) or trajectory clustering**.
- **Implementation Status:** **0% Complete (Completely Unimplemented).**
- **Artifacts:** No clustering scripts, time-series distance matrices, cluster assignments, silhouette scores, or trajectory plots exist in the repository. The clustering component in the dissertation title is entirely unexecuted.

---

## 9. Chapter and Dissertation Document Status

Inspected directly on disk:

### 9.1 Chapter 2 (Literature Review)
- **Authoritative File:** [`chapter_2_final_submitted_1600.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/chapter_2_final_submitted_1600.md)
- **Duplicate Copy:** [`literature_survey_chapter.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/literature_survey_chapter.md) (Byte-for-byte identical copy).
- **Word Count:** 2,296 words.
- **Content:** Complete literature review covering Product Space theory (Hausmann, Klinger, Hidalgo), National Innovation Systems (Nelson, Lundvall), R&D additionality, and the theoretical tension between Adjacent Reinforcement and Compensatory Distance-Bridging. Includes a complete 28-entry bibliography.

### 9.2 Chapter 3 (Methodology)
- **Standalone Chapter:** **DOES NOT EXIST ON DISK** (`chapter_3_methodology.md` was never created as a finalized standalone chapter).
- **Drafting Evidence Package:** [`results/week6/chapter3_drafting_evidence.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/chapter3_drafting_evidence.md)
- **Word Count:** 5,297 words.
- **Content:** An audited evidence package with 9 detailed sections covering research design, sample selection, RCA/LOCO mathematical formulas, Layer A PPML, Layer B logistic entry models, rare-event corrections (Firth/Conditional Logit), wild bootstrap, ML validation, and missing data audits.
- **Deficiencies:** Lacks a formal bibliography/references section at the end; contains an outdated statement claiming Model A2 uses country-product fixed effects (refuted by code audit).

### 9.3 Research Ethics & IRB Status
- **Audit Finding:** No institutional ethics approval document or IRB exemption certificate exists in the repository. Neither Chapter 2 nor the Chapter 3 evidence package claims formal IRB approval. The research relies exclusively on public, aggregate, non-human, archival secondary data (UN Comtrade and World Bank).

---

## 10. Consolidated Baseline Empirical Comparison Table

To ensure strict empirical clarity, the three analytical layers are consolidated below, preserving their distinct estimands, sample sizes, and evaluation metrics:

```
========================================================================================================================
Consolidated Empirical Baseline: Layer A, Layer B, and Machine Learning
========================================================================================================================
Analytical Layer          Layer A: Export Volume       Layer B: Discrete Entry      Machine Learning Benchmark
------------------------------------------------------------------------------------------------------------------------
Primary Model Identifier  Model A2 (Two-Way FE PPML)   Model B2 (Macro Baseline)    Logit GLM (Grouped LOCO-CV)
Dependent Variable        Continuous Exports (USD)     Binary Entry Event (0/1)     Binary Entry Event (0/1)
Sample Universe           324 Products (2011-2024)     24 Target Goods (2011-2024)  24 Target Goods (2011-2024)
Estimation Sample (N)     79,704 observations          4,147 observations           4,147 observations (18 folds)
Zero / Event Counts       3,797 zero-export rows       166 positive entry events    166 positive entry events
Base Event / Zero Rate    4.76% zeros                  4.003% entry rate            4.003% entry rate

Estimator                 Poisson Pseudo-MLE (GLM)     Binomial Logit (GLM)         L2-Regularized Logistic (CV)
Fixed Effects Structure   Sector (6) + Year (13) FE    None (Pooled Macro)          Out-of-Country Validation
Clustering / Covariance   Country Cluster (G=18)       Country Cluster (G=18)       Out-of-Fold Evaluation

--- Key Coefficients & Estimates ---
Capability Density (Omega)+8.8245*** (SE 1.4853)       +1.8779 (SE 3.5209)          Feature Ranked #3 (SHAP: 0.2700)
  p-value                 p < 0.0001                   p = 0.5938                   —
R&D Expenditure (% GDP)   +0.3089 (SE 0.3184)          +0.2821 (SE 0.3728)          Feature Ranked #2 (SHAP: 0.2917)
  p-value                 p = 0.3319                   p = 0.4493                   —
Density x R&D Interaction -1.4743** (SE 0.6046)        +0.7704 (SE 1.5991)          Feature Ranked #4 (SHAP: 0.1761)
  p-value                 p = 0.0147                   p = 0.6300                   —
  95% Confidence Interval [-2.6593, -0.2893]           [-2.3638, +3.9045]           —
log(GDP) Control          +0.4626*** (SE 0.0687)       -0.2906** (SE 0.1150)        Feature Ranked #5 (SHAP: 0.1400)
Trade Openness Control    +0.0051*** (SE 0.0011)       +0.0039*** (SE 0.0009)       Feature Ranked #1 (SHAP: 0.3771)

--- Average Marginal Effects / Performance Metrics ---
Primary Evaluated Metric  Conditional Elasticity       Conditional AME Contrast     Out-of-Country Predictive Fit
Metric Point Estimate     d(ln Y)/d(RD) = 0.31 - 1.47O AME(0.50) - AME(0.10)        ROC-AUC: 0.6947
Uncertainty / p-value     Interaction p = 0.0147       Delta = +0.0423 (p = 0.2860) PR-AUC: 0.0821, Brier: 0.0380
Benchmark Comparison      Deviance: 1.92e+14           Null Bootstrap p = 0.6547    Tree models fail (XGB: 0.5558)
========================================================================================================================
```

---

## 11. What Is Actually Complete, What Is Partially Complete, and What Is Not Yet Established

### 11.1 What Is Actually Complete (Authoritative & Verified)
1. **Raw Ingestion & Caching:** UN Comtrade 288-file JSON cache and WDI raw tables are 100% complete, verified on disk, and fully reproducible offline.
2. **Metadata Architecture:** Curated country list (18 economies), product mappings (324 total, 24 target), and indicator dictionaries are fully standardized.
3. **Product-Space Network Engineering:** Balassa RCA, annual LOCO proximity networks, and capability densities are mathematically verified and deterministically reproducible.
4. **HS 8803 Treatment:** The 54 unobserved post-2021 records for HS 8803 are correctly identified and preserved as missing rather than imputed as zeros.
5. **Layer A Econometric Models:** Pooled and Two-Way FE PPML models are estimated, logged, and audited.
6. **Layer B Econometric Baseline & Rare-Event Robustness:** Models B1–B5 (Logit, Two-Way FE, Firth penalized, Conditional logit) and the Webb wild cluster bootstrap are completely executed and verified.
7. **Comprehensive Sensitivity Analyses:** RCA outcome threshold (0.8/1.0/1.2), density threshold (dual & density-only), lag sensitivity (Approach A & Approach B), and ecosystem control inclusions are fully computed and tabulated across 20 specifications.
8. **Literature Review:** Chapter 2 is completely written (2,296 words) with a complete bibliography.

### 11.2 What Is Partially Complete
1. **Chapter 3 (Methodology):** Fully compiled as an audited evidence package ([`chapter3_drafting_evidence.md`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/results/week6/chapter3_drafting_evidence.md), 5,297 words), but not yet finalized as a standalone chapter file, lacking an end-of-chapter bibliography, and containing a fixed-effects narrative discrepancy.
2. **Machine Learning Pipeline:** Grouped LOCO-CV benchmarks (Logit, RF, XGBoost) and full-sample SHAP values are executed, but ML is not integrated into a unified out-of-fold explainability pipeline.
3. **Environment Specification:** [`requirements.txt`](file:///c:/Users/tngur/Desktop/modules/sem2/rp/Innovation_Ecosystem/requirements.txt) exists, but omits `scikit-learn`, `xgboost`, and `shap`.

### 11.3 What Is Not Yet Established / Completely Unimplemented
1. **Dynamic Time Warping (DTW) Trajectory Clustering:** **0% implemented.** No code, distance matrices, cluster assignments, or trajectory plots exist anywhere in the repository.
2. **Statistical Support for Interaction Hypotheses:** Neither Hypothesis 1 (Adjacent Reinforcement) nor Hypothesis 2 (Compensatory Leapfrogging) is supported by the data ($p = 0.6300$ for baseline interaction; $p = 0.2860$ for marginal effect contrast; bootstrap $p = 0.6547$).
3. **Causal Machine Learning:** The current tree-based models fail to demonstrate predictive superiority over linear logit out-of-country (ROC-AUC 0.5558 vs 0.6947) and do not support causal inferences.
4. **Standalone Chapter 4 (Results) and Chapter 5 (Discussion):** No draft files exist for the empirical results or conclusion chapters.

---

## 12. Verified Problems Versus Potential Problems

### 12.1 Verified Problems (Evidence-Backed Ground Truth)
1. **Narrative Discrepancy in Model A2:** The methodology text asserts that Model A2 has country-product fixed effects with country-product clustered SEs. The code actually runs Sector Fixed Effects (6 dummies) and Year Fixed Effects (13 dummies) with country-clustered SEs ($G=18$).
2. **Missing Standalone Files:** `results/FINAL_REPORT.md` and `chapter_3_methodology.md` do not exist on disk.
3. **Title vs Code Mismatch:** The dissertation title promises "Trajectory Clustering", but DTW trajectory clustering is completely absent from the codebase.
4. **Out-of-Support Evaluation in Sensitivity:** In `Density_Only_RCA_1.2`, the estimation sample maximum density is 0.4722. Evaluating AME at $\Omega = 0.50$ is an out-of-support extrapolation.
5. **Severe Country Attrition in Researchers Indicator:** World Bank indicator `researchers_rd` is missing for 100% of Israel's records ($N=204$), Brazil ($N=181$), and India ($N=178$), causing non-random sample distortion.
6. **Extreme Sparse Events in Pharmaceuticals:** Only 5 entry events exist across 329 observations in pharmaceuticals, causing severe finite-sample bias in sector-stratified models.

### 12.2 Potential Problems (Theoretical or Plausible Risks Requiring Testing)
1. **Upstream Preprocessing Information Sharing:** While LOCO removes direct circularity in proximity, calculating world denominators and the product space network on the pooled 18-country dataset prior to cross-validation could theoretically introduce weak transductive feature leakage.
2. **Small Cluster Count ($G=18$):** Although the Webb wild cluster bootstrap confirmed the conventional test result ($p = 0.6547$), 18 clusters remains on the lower boundary for asymptotic cluster-robust inference.
3. **Two-Year Lag Appropriateness:** If the gestation period between R&D investments and export competitiveness exceeds two years, a 2-year lag may fail to capture delayed technological breakthroughs.
4. **Omitted Quality / Unit-Value Heterogeneity:** Balassa RCA treats all export values equally, potentially missing quality upgrading within HS-4 categories.

---

## 13. Decisions We Must Not Make Yet

Before advancing to the next modelling phase, the following decisions must be strictly withheld:
1. **Do NOT alter baseline model specifications:** Do not change Model A1, A2, or B1–B5 in an attempt to force statistical significance on the interaction term.
2. **Do NOT discard the null interaction finding:** A robust null finding across 20 specifications is an important empirical result: domestic R&D expenditure does not disproportionately reinforce adjacent entry over distant entry in these 18 economies.
3. **Do NOT quietly delete the Trajectory Clustering title:** Do not drop trajectory clustering without deciding whether to build the module or submit a formal title change request to the university degree committee.
4. **Do NOT impute arbitrary values for missing R&D:** Do not fill India and Malaysia's missing R&D years with linear interpolation or mean substitution without formal sensitivity justification.
5. **Do NOT claim machine learning "validated" the economic theory:** Tree models performed poorly out-of-country; SHAP values must be presented as descriptive feature importance, not causal validation.

---

## 14. Recommended Order for the Next Modelling Phase (Phase 1 Roadmap)

When authorized to begin model development and pipeline enhancement, the recommended sequence of work is:

1. **Step 1: Formal Decision on Trajectory Clustering & Title Alignment**
   - *Option A:* Build a focused, defensible Dynamic Time Warping (DTW) module that clusters countries based on their 16-year capability-density and R&D evolution paths (e.g. using `tslearn` or `fastdtw`), fulfilling the promised dissertation title.
   - *Option B:* Formally amend the dissertation title to remove "and Trajectory Clustering" and focus on "Gradient Boosting and Product Space Econometrics".
2. **Step 2: Methodological Realignment of Layer A PPML Narrative**
   - Align the written methodology in Chapter 3 with the actual Sector + Year FE specification, or test a true High-Dimensional Fixed Effects (HDFE) PPML model using `pyhdfe` / `linearmodels` to determine whether country-product fixed effects alter Layer A results.
3. **Step 3: Harmonize and Finalize Chapter 3**
   - Create `chapter_3_methodology.md` as an authoritative standalone file, incorporating the corrected Layer A description, adding the formal bibliography, and explicitly documenting the empirical boundaries of the ML validation scheme.
4. **Step 4: Execute Causal / Predictive ML Pipeline Refinement**
   - Refactor the ML benchmark to compute out-of-fold SHAP explanations and tune tree hyperparameters (or evaluate regularized penalized linear baselines) to address the rare-event overfitting observed in XGBoost.
5. **Step 5: Draft Chapter 4 (Empirical Results) and Chapter 5 (Discussion)**
   - Present the empirical findings transparently: robust capability density effects in trade volumes (Layer A), macroeconomic openness driving entry (Layer B), and a statistically invariant R&D interaction across 20 sensitivity checks.
