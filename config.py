
from pathlib import Path

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
AUDIT_DIR = DATA_DIR / "audit"
DQ_DIR = RESULTS_DIR / "data_quality"

WDI_RAW_DIR = RAW_DIR / "wdi"
OECD_RAW_DIR = RAW_DIR / "oecd"
WIPO_RAW_DIR = RAW_DIR / "wipo"
TAIWAN_RAW_DIR = RAW_DIR / "taiwan"
WITS_RAW_DIR = RAW_DIR / "wits"
EDUCATION_RAW_DIR = RAW_DIR / "education"

MASTER_DIR = PROCESSED_DIR / "master"
GAP_ANALYSIS_DIR = PROCESSED_DIR / "gap_analysis"
COVERAGE_DIR = PROCESSED_DIR / "coverage"

AUDIT_18_DIR = AUDIT_DIR / "18_country"
COMTRADE_AUDIT_DIR = AUDIT_DIR / "comtrade"
SOURCES_AUDIT_DIR = AUDIT_DIR / "sources"

MODELS_DIR = RESULTS_DIR / "models"
ROBUSTNESS_DIR = RESULTS_DIR / "robustness"
TRAJECTORIES_DIR = RESULTS_DIR / "trajectories"
FIGURES_DIR = RESULTS_DIR / "figures"
DECISION_DIR = RESULTS_DIR / "decision_analytics"

LAYER_A_PANEL = PROCESSED_DIR / "layer_a" / "layer_a_gravity_panel.csv"
LAYER_B_PANEL = MODELS_DIR / "layer_b_at_risk_complete.csv"
SECTOR_DISTRIBUTION = ROBUSTNESS_DIR / "sector_entry_distribution.csv"
DTW_DISTANCE_MATRIX = TRAJECTORIES_DIR / "dtw_distance_matrix.csv"
DTW_ASSIGNMENTS = TRAJECTORIES_DIR / "dtw_cluster_assignments.csv"
B7_TEST_PREDICTIONS = RESULTS_DIR / "week6" / "final" / "improvement" / "xgboost_b7" / "b7_predictions.csv"

STUDY_START = 2009
STUDY_END = 2024
STUDY_YEARS = list(range(STUDY_START, STUDY_END + 1))
STUDY_START_YEAR = STUDY_START
STUDY_END_YEAR = STUDY_END
LAG_OFFSET = 2
ESTIMATION_START_YEAR = 2011

COUNTRIES = {"USA": "United States", "DEU": "Germany", "JPN": "Japan", "FRA": "France", "GBR": "United Kingdom", "KOR": "South Korea", "SGP": "Singapore", "ISR": "Israel", "NLD": "Netherlands", "IRL": "Ireland", "CHN": "China", "IND": "India", "BRA": "Brazil", "MEX": "Mexico", "POL": "Poland", "CZE": "Czechia", "TUR": "Turkey", "MYS": "Malaysia"}

COUNTRY_LIST = list(COUNTRIES.keys())
NUM_COUNTRIES = len(COUNTRY_LIST)

COUNTRY_REPORTER_CODES = {"USA": 842, "DEU": 276, "JPN": 392, "FRA": 251, "GBR": 826, "KOR": 410, "SGP": 702, "ISR": 376, "NLD": 528, "IRL": 372, "CHN": 156, "IND": 699, "BRA": 76, "MEX": 484, "POL": 616, "CZE": 203, "TUR": 792, "MYS": 458}
COMTRADE_CODES = COUNTRY_REPORTER_CODES

WDI_INDICATORS = {"rd_expenditure": "GB.XPD.RSDV.GD.ZS", "researchers_rd": "SP.POP.SCIE.RD.P6", "patent_resident": "IP.PAT.RESD", "patent_nonresident": "IP.PAT.NRES", "scientific_publications": "IP.JRN.ARTC.SC", "fixed_broadband": "IT.NET.BBND.P2", "internet_users": "IT.NET.USER.ZS", "tertiary_enrolment": "SE.TER.ENRR", "government_education": "SE.XPD.TOTL.GD.ZS", "fdi": "BX.KLT.DINV.WD.GD.ZS", "manufacturing_value_added": "NV.IND.MANF.ZS", "trade_openness": "NE.TRD.GNFS.ZS", "gdp_current_usd": "NY.GDP.MKTP.CD", "population_total": "SP.POP.TOTL", "merchandise_exports_total": "TX.VAL.MRCH.CD.WT", "hightech_exports": "TX.VAL.TECH.MF.ZS"}
INDICATORS = WDI_INDICATORS

INDICATOR_LABELS = {"TX.VAL.TECH.MF.ZS": "High-tech exports (% manufactured exports)", "GB.XPD.RSDV.GD.ZS": "R&D expenditure (% GDP)", "SP.POP.SCIE.RD.P6": "Researchers in R&D (per million people)", "IP.PAT.RESD": "Patent applications, residents", "IP.PAT.NRES": "Patent applications, non-residents", "IT.NET.USER.ZS": "Internet users (% population)", "IT.NET.BBND.P2": "Fixed broadband subscriptions (per 100)", "SE.TER.ENRR": "Tertiary enrolment rate (% gross)", "SE.XPD.TOTL.GD.ZS": "Gov. expenditure on education (% GDP)", "BX.KLT.DINV.WD.GD.ZS": "FDI net inflows (% GDP)", "NV.IND.MANF.ZS": "Manufacturing value added (% GDP)", "NE.TRD.GNFS.ZS": "Trade openness (% GDP)", "NY.GDP.MKTP.CD": "GDP (current USD)", "TX.VAL.MRCH.CD.WT": "Merchandise exports (current USD)"}

VALIDATION_DIR = RESULTS_DIR / "validation"

EXPECTED_COUNTRIES = list(COUNTRIES.keys())
EXPECTED_SECTORS = ['Advanced Industrial Machinery', 'Aerospace', 'Computers and Electronics', 'Electrical Machinery', 'Pharmaceuticals', 'Scientific and Medical Instruments', 'Telecommunications and Electronics']