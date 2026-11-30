import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from xgboost import XGBClassifier
import shap

from config import DATA_DIR, RESULTS_DIR, RAW_DIR, PROCESSED_DIR, LAYER_B_PANEL, FIGURES_DIR

plt.switch_backend('Agg')

PANEL_B_FILE = LAYER_B_PANEL
RESULTS_W6 = RESULTS_DIR / "robustness"
MODELS_DIR = RESULTS_W6 / "models"
PANELS_DIR = RESULTS_W6 / "panels"
HYP_DIR = RESULTS_W6 / "hypothesis_tests"
FIG_DIR = FIGURES_DIR
AUDIT_DIR = RESULTS_W6 / "audit"

WDI_PATH = RAW_DIR / "wdi" / "wdi_raw_wide.csv"
LAYER_A_FILE = PROCESSED_DIR / "layer_a" / "layer_a_capability_panel.csv"
LOCO_FILE = PROCESSED_DIR / "layer_b" / "loco_density_all_years.csv"