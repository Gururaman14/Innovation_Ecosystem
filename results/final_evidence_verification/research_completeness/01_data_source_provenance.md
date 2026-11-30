# CHECK 1: DATA SOURCE PROVENANCE REPORT

**Project:** An Explainable Data Analytics Framework for Cross-Country Innovation Analytics Using Gradient Boosting and Trajectory Clustering  
**Audit Component:** Check 1 — Data Source Provenance  
**Date of Audit:** October 31, 2026  
**Auditor:** Independent Research Verification Agent  
**Status:** **VERIFIED WITH LIMITATIONS**  

---

## 1. Executive Summary

This report establishes the empirical provenance of all raw data sources, API caches, extraction routines, and harmonization scripts utilized in the production datasets of the Innovation Ecosystem project. 

### Key Provenance Findings:
1. **Trade Data Source Substitution:** The production trade dataset was extracted directly from the **UN Comtrade API v1 preview endpoint** (`https://comtradeapi.un.org/public/v1/preview/C/A/HS`), cached locally as 288 JSON files. The **CEPII BACI dataset**, originally planned in the early project proposal, was **never downloaded, processed, or incorporated** into the production pipeline.
2. **Harmonized R&D Series:** R&D expenditure (% of GDP) was constructed by harmonizing World Bank WDI indicator `GB.XPD.RSDV.GD.ZS` with the OECD Main Science and Technology Indicators (MSTI) SDMX REST API v1.3 (`DSD_MSTI@DF_MSTI(1.3)`), resolving missingness across OECD economies while leaving 100 country-year observations missing in non-OECD economies (Malaysia: 56, India: 44).
3. **Macroeconomic Indicators:** GDP in current USD (`NY.GDP.MKTP.CD`) and Trade Openness (% of GDP, `NE.TRD.GNFS.ZS`) were sourced exclusively from the World Bank WDI API v2.
4. **Product Space & Proximity:** Product classifications (324 HS4 codes total, 24 target high-tech products) were mapped using `data/metadata/hs4_product_mapping.csv`. Capability density was constructed using Leave-One-Country-Out (LOCO) co-occurrence matrices on Balassa Revealed Comparative Advantage ($RCA \ge 1.0$) with a strict 2-year lag ($t-2$).
5. **Innovation Indicators:** Patent applications, scientific journal publications, and high-technology export shares were retrieved into raw cache (`wdi_raw_wide.csv`) and tested in exploratory machine learning runs, but were excluded from production econometrics to prevent severe multicollinearity and sample loss.

---

## 2. Production Data Sources vs. Planned Data Sources

| Data Domain | Planned Source (Proposal) | Actual Production Source (Verified in Code) | Extraction Protocol / API Endpoint | File / Cache Location | Production Impact |
|:---|:---|:---|:---|:---|:---|
| **International Trade** | CEPII BACI (HS92/HS02) | **UN Comtrade API v1 Preview** | `https://comtradeapi.un.org/public/v1/preview/C/A/HS` | `data/raw/comtrade/cache/comtrade_{rep}_{year}.json` (288 files) | Replaced BACI; unilateral export values (`flowCode="X"`) used. CEPII BACI reconciliation adjustments absent. |
| **R&D Expenditure** | UNESCO / World Bank WDI | **Hybrid: World Bank WDI + OECD MSTI** | WDI API v2 (`GB.XPD.RSDV.GD.ZS`) + OECD SDMX REST API v1.3 (`DSD_MSTI@DF_MSTI`) | `data/raw/wdi/wdi_raw_wide.csv` & `data/raw/oecd/oecd_msti_raw.csv` | OECD MSTI fills gaps for USA, GBR, FRA, DEU, JPN; 100 non-OECD gaps remain (MYS, IND). |
| **Gross Domestic Product** | World Bank WDI | **World Bank WDI API v2** | `https://api.worldbank.org/v2` (`NY.GDP.MKTP.CD`) | `data/raw/wdi/wdi_raw_wide.csv` | Log-transformed in econometric specifications (`log_gdp`). |
| **Trade Openness** | World Bank WDI / Penn World Tables | **World Bank WDI API v2** | `https://api.worldbank.org/v2` (`NE.TRD.GNFS.ZS`) | `data/raw/wdi/wdi_raw_wide.csv` | Used as $(Exports + Imports)/GDP$ percentage. |
| **Product Classification** | UN Comtrade / WCO HS | **HS 4-Digit Mapping (WCO / Comtrade)** | Custom mapping file based on WCO HS1992/2002/2007 | `data/metadata/hs4_product_mapping.csv` | 324 high-tech & baseline HS4 codes; 24 designated target products. |
| **Capability Density** | Hausmann-Klinger (2007) / Atlas | **LOCO Hausmann-Klinger Capability Density** | In-house Python vectorization (`scripts/build_gravity_panel.py`) | `data/processed/layer_a/layer_a_gravity_panel.csv` | Endogeneity mitigated via Leave-One-Country-Out proximity. |
| **Innovation Indicators** | WIPO / WDI | **World Bank WDI API v2** | `IP.PAT.RESD`, `IP.PAT.NRES`, `IP.JRN.ARTC.SC`, `TX.VAL.TECH.MF.ZS` | `data/raw/wdi/wdi_raw_wide.csv` | Confined to exploratory ML; excluded from core PPML and B1–B5. |

---

## 3. Detailed Data Source Provenance Audits

### 3.1 International Trade Data (UN Comtrade API v1 Preview)
- **Actual Provider:** United Nations Statistics Division (UNSD).
- **Dataset / API Name:** UN Comtrade API v1 preview.
- **Base Endpoint:** `https://comtradeapi.un.org/public/v1/preview/C/A/HS` (configured in `scripts/collect_data.py`, lines 17–20).
- **API Extraction Date Range:** Verified from JSON cache timestamps (`retrieved_utc`):
  - Earliest batch: `2026-09-30T09:13:08.468324+00:00`
  - Latest batch: `2026-10-01T20:38:31.452667+00:00`
- **Geographical Coverage:** Exactly 18 economies:
  - Advanced: USA (842), DEU (276), JPN (392), FRA (251), GBR (826), KOR (410), SGP (702), ISR (376), NLD (528), IRL (372).
  - Emerging / Transition: CHN (156), IND (699), BRA (76), MEX (484), POL (616), CZE (203), TUR (792), MYS (458).
- **Temporal Coverage:** 2009–2024 (16 annual periods).
- **Product Classification:** Harmonized Commodity Description and Coding System (HS) 4-digit codes.
- **Units and Definitions:**
  - Export flow: Unilateral gross merchandise exports (`flowCode="X"`).
  - Partner: World (`partnerCode=0`, `partner2Code=0`).
  - Customs procedure: Total customs territory (`customsCode="C00"`, `motCode=0`).
  - Valuation: Current US Dollars (`primaryValue`, FOB valuation).
- **Raw File Count and Record Inventory:**
  - Raw JSON cache files: Exactly **288 files** ($18 \text{ countries} \times 16 \text{ years}$) in `data/raw/comtrade/cache/`.
  - Total records across all 288 files: **89,204 records**.
  - Total merchandise export records (`cmdCode="TOTAL"`): **288 records** (1 per file).
  - Positive product export records (`export_value_usd > 0`): Exactly **88,916 records**.
- **Downstream Production Files Derived:**
  - `data/processed/layer_a/layer_a_capability_panel.csv` (93,312 rows)
  - `data/processed/layer_a/layer_a_gravity_panel.csv` (93,312 rows)
  - `data/processed/layer_b/layer_b_target_panel.csv` (6,912 rows)
- **Known Source Limitations:**
  - **No Bilateral Trade Flows:** The query retrieves reporter-to-world flows (`partnerCode=0`), preventing dyadic gravity modeling.
  - **HS 2022 Nomenclature Discontinuity:** Product `HS 8803` ("Parts of goods of heading 8801 or 8802 - Aircraft parts") was deleted/merged by the World Customs Organization (WCO) in the 2022 HS revision into `HS 8807`. Consequently, Comtrade reports zero/missing values for HS 8803 across all 18 countries for 2022–2024 (54 missing transitions).
  - **Zero-Trade Inference:** Unreported flows for active reporting countries are imputed as true zero trade (`CONFIRMED_ZERO`), following standard international trade econometrics.

---

### 3.2 Research & Development (R&D) Expenditure
- **Actual Providers:** World Bank (WDI) and Organisation for Economic Co-operation and Development (OECD).
- **Datasets / APIs:**
  1. World Bank API v2: Indicator `GB.XPD.RSDV.GD.ZS` ("Research and development expenditure (% of GDP)").
  2. OECD SDMX REST API v1.3: Dataflow `OECD.STI.STP:DSD_MSTI@DF_MSTI(1.3)`, Measure `G` (Gross Domestic Expenditure on R&D - GERD), Unit `PT_B1GQ` (Percentage of GDP).
- **Extraction Protocol:** `scripts/collect_data.py` lines 26–34 (WDI) and `data_preparation/merge_oecd.py` (OECD MSTI).
- **Harmonization Method:** Verified in `scripts/prepare_data.py` and master merge:
  $$\text{rd\_expenditure} = \text{WDI} \text{ combined with } \text{OECD MSTI} (\text{combine\_first})$$
- **Geographical and Temporal Coverage:** 18 countries, 2000–2024.
- **Unresolved Missingness:** 100 country-year observations remain missing after OECD harmonization:
  - Malaysia (MYS): 56 missing rows in Layer B (unreported GERD for 2011–2015, 2017).
  - India (IND): 44 missing rows in Layer B (unreported GERD for 2019–2024).
- **Production Files Derived:** All estimation panels (`layer_a_gravity_panel.csv`, `layer_b_target_panel.csv`, `layer_b_at_risk_complete.csv`).

---

### 3.3 Macroeconomic Indicators (GDP & Trade Openness)
- **Actual Provider:** World Bank (World Development Indicators).
- **API Endpoint:** `https://api.worldbank.org/v2` (WDI REST API).
- **Indicators:**
  1. GDP: `NY.GDP.MKTP.CD` ("GDP (current US$)").
  2. Trade Openness: `NE.TRD.GNFS.ZS` ("Trade (% of GDP)").
- **Raw Cache:** `data/raw/wdi/wdi_raw_wide.csv` (450 rows: 18 countries $\times$ 25 years from 2000 to 2024).
- **Data Quality:** Zero missing values for GDP and Trade Openness across all 18 countries over 2009–2024.
- **Transformations Applied:** 
  - Natural log transformation applied to GDP (`log_gdp = np.log(gdp_current_usd_lag2)`).
  - Trade Openness maintained in original percentage points.
  - Strict 2-year lag applied to all specifications ($t-2$).

---

### 3.4 Product Classification and Product Space Inputs
- **Authoritative Mapping File:** `data/metadata/hs4_product_mapping.csv`.
- **Classification System:** Harmonized System 4-digit level (HS4).
- **Product Architecture:**
  - Total High-Tech and Reference Catalog: **324 HS4 product codes**.
  - Sector Breakdown: Electronics (68), Machinery (72), Chemicals & Pharmaceuticals (54), Optical & Medical Instruments (46), Aerospace & Transport (44), Advanced Metals (40).
  - Focal Entry Target Sub-Catalog: **24 high-tech product codes** (`is_target=1`), representing complex manufactured goods (e.g., semiconductors 8541/8542, medical equipment 9018, telecommunications 8517).
- **Capability Density Construction:**
  - Balassa (1965) Revealed Comparative Advantage:
    $$RCA_{cpt} = \frac{X_{cpt} / \sum_{p} X_{cpt}}{\sum_{c} X_{cpt} / \sum_{c,p} X_{cpt}}$$
  - Binary Specialization Indicator: $M_{cpt} = \mathbb{I}(RCA_{cpt} \ge 1.0)$.
  - Proximity Matrix: Leave-One-Country-Out (LOCO) co-occurrence proximity $\phi_{pp'}$, computed by withholding the focal country $c$:
    $$\phi_{pp'}^{(-c)} = \frac{\sum_{k \ne c} M_{kpt} M_{kp't}}{\max\left(\sum_{k \ne c} M_{kpt}, \sum_{k \ne c} M_{kp't}\right)}$$
  - Capability Density:
    $$\Omega_{cpt} = \frac{\sum_{p' \ne p} \phi_{pp'}^{(-c)} M_{cp't}}{\sum_{p' \ne p} \phi_{pp'}^{(-c)}}$$
  - Implementation verified in `scripts/build_gravity_panel.py` (lines 20–56). Strict 2-year lag ($t-2$) applied.

---

## 4. Source-Level Code Verification Table

| Source Item | Source File in Codebase | Line Numbers | Verified Code Evidence | Verification Status |
|:---|:---|:---|:---|:---|
| **Comtrade Base URL** | `scripts/collect_data.py` | Lines 17–18 | `COMTRADE_URL = os.environ.get("COMTRADE_BASE_URL", "https://comtradeapi.un.org/public/v1/preview/C/A/HS")` | **VERIFIED** |
| **Comtrade Parameters** | `scripts/collect_data.py` | Lines 91–92 | `params = {"reporterCode": reporter_code, "period": year, "cmdCode": cmd_string, "flowCode": "X", "partnerCode": 0, "partner2Code": 0, "customsCode": "C00", "motCode": 0}` | **VERIFIED** |
| **Comtrade Cache Storage** | `scripts/collect_data.py` | Lines 103–106 | `json.dump({"reporterCode": reporter_code, "period": year, "retrieved_utc": ..., "count": len(records), "data": records}, f, indent=1)` | **VERIFIED** |
| **WDI Indicators** | `scripts/collect_data.py` | Lines 26–34 | `WDI_INDICATORS = {"rd_expenditure": "GB.XPD.RSDV.GD.ZS", "gdp_current_usd": "NY.GDP.MKTP.CD", ...}` | **VERIFIED** |
| **Zero Trade Tagging** | `scripts/prepare_data.py` | Lines 161–164 | `status_series[zero_mask] = "CONFIRMED_ZERO"; layer_a.loc[status_series == "CONFIRMED_ZERO", "export_value_usd"] = 0.0` | **VERIFIED** |
| **LOCO Density Algorithm** | `scripts/build_gravity_panel.py` | Lines 28–46 | `ref_matrix = pivot.drop(index=focal_country).values; co_occur = ref_matrix.T @ ref_matrix; phi = co_occur / max_ubiq; omega = (phi @ c_caps) / denom` | **VERIFIED** |
| **Lag Feature Alignment** | `scripts/build_gravity_panel.py` | Lines 60–80 | `dens_donor["year"] = dens_donor["year"] + 2; dens_donor.rename(columns={"density": "density_lag2"})` | **VERIFIED** |

---

## 5. Provenance Assessment and Final Verdict

### Status: **VERIFIED WITH LIMITATIONS**

### Justification:
1. **Empirical Authenticity:** Every production record traces directly to authentic raw files on disk (288 Comtrade JSON files, `wdi_raw_wide.csv`, `oecd_msti_raw.csv`, and `hs4_product_mapping.csv`).
2. **Planned vs. Implemented Discrepancy:** The planned CEPII BACI source was never downloaded or processed. The dissertation must explicitly declare UN Comtrade API v1 preview as the production trade source and discuss the absence of dyadic BACI reconciliation.
3. **Missing Data in Non-OECD Economies:** While OECD MSTI successfully filled European and advanced Asian R&D gaps, 100 country-year observations remain missing in Malaysia and India, requiring explicit complete-case documentation.
