import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
data_file = ROOT / "results" / "week5" / "panels" / "layer_b_at_risk_complete.csv"

df = pd.read_csv(data_file)
df = df[df["capability_lag2"] == 0.0].copy()
df["log_gdp"] = np.log(df["gdp_current_usd_lag2"])
df["rd"] = df["rd_expenditure_lag2"]
df["density"] = df["lagged_density"]
df["openness"] = df["trade_openness_lag2"]
df["inter"] = df["density"] * df["rd"]

y = df["product_entry"].values
clusters = df["country"].values

core_vars = ["density", "rd", "inter", "log_gdp", "openness"]
X_base = sm.add_constant(df[core_vars])

# 1. LPM 1: Pooled Macro (comparable to Logit B2)
print("Fitting LPM 1 (Pooled Macro)...")
lpm1 = sm.OLS(y, X_base).fit(cov_type="cluster", cov_kwds={"groups": clusters})

# 2. LPM 2: Product FE + Year FE (comparable to Logit B3)
print("Fitting LPM 2 (Product + Year FE)...")
prod_dummies = pd.get_dummies(df["product_code"], prefix="prod", drop_first=True, dtype=float)
yr_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)
X_lpm2 = pd.concat([X_base, prod_dummies, yr_dummies], axis=1)
lpm2 = sm.OLS(y, X_lpm2).fit(cov_type="cluster", cov_kwds={"groups": clusters})

# 3. LPM 3: Country FE + Product FE + Year FE (Three-Way FE)
print("Fitting LPM 3 (Country + Product + Year FE)...")
cntry_dummies = pd.get_dummies(df["country"], prefix="cntry", drop_first=True, dtype=float)
X_lpm3 = pd.concat([df[core_vars], cntry_dummies, prod_dummies, yr_dummies], axis=1)
X_lpm3 = sm.add_constant(X_lpm3)
lpm3 = sm.OLS(y, X_lpm3).fit(cov_type="cluster", cov_kwds={"groups": clusters})

# 4. LPM 4: Country FE + Year FE
print("Fitting LPM 4 (Country + Year FE)...")
X_lpm4 = pd.concat([df[core_vars], cntry_dummies, yr_dummies], axis=1)
X_lpm4 = sm.add_constant(X_lpm4)
lpm4 = sm.OLS(y, X_lpm4).fit(cov_type="cluster", cov_kwds={"groups": clusters})

lpm_models = {
    "LPM 1 (Pooled Macro)": lpm1,
    "LPM 2 (Product + Year FE)": lpm2,
    "LPM 3 (Three-Way FE: Country+Prod+Yr)": lpm3,
    "LPM 4 (Country + Year FE)": lpm4
}

for name, m in lpm_models.items():
    print(f"\n=== {name} ===")
    print(f"R-squared: {m.rsquared:.4f}, N: {m.nobs}")
    for v in core_vars:
        if v in m.params:
            ci = m.conf_int().loc[v]
            print(f"  {v}: b={m.params[v]:.4f}, se={m.bse[v]:.4f}, p={m.pvalues[v]:.4f}, 95% CI=[{ci[0]:.4f}, {ci[1]:.4f}]")
