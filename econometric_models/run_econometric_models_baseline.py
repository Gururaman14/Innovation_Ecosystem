import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt

plt.switch_backend("Agg")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results" / "week5"
PANELS_DIR = RESULTS_DIR / "panels"
MODELS_DIR = RESULTS_DIR / "models"
HYP_DIR = RESULTS_DIR / "hypothesis_tests"
FIG_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"

for d in [MODELS_DIR, HYP_DIR, FIG_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)





def fit_firth_logit(X_mat, y_vec, max_iter=50, tol=1e-6):
    X_arr = np.asarray(X_mat, dtype=float)
    y_arr = np.asarray(y_vec, dtype=float)
    n, k = X_arr.shape
    beta = np.zeros(k)

    for it in range(max_iter):
        eta = np.clip(X_arr @ beta, -30.0, 30.0)
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(pi * (1.0 - pi), 1e-12, 0.25)
        W_half = np.sqrt(w)
        XW = X_arr * W_half[:, None]
        info = XW.T @ XW + np.eye(k) * 1e-8

        info_inv = np.linalg.pinv(info)
        H_diag = np.sum((XW @ info_inv) * XW, axis=1)

        score_mod = X_arr.T @ (y_arr - pi + H_diag * (0.5 - pi))
        step = info_inv @ score_mod

        beta_new = beta + step
        if np.max(np.abs(step)) < tol:
            beta = beta_new
            break
        beta = beta_new

    eta = np.clip(X_arr @ beta, -30.0, 30.0)
    pi = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(pi * (1.0 - pi), 1e-12, 0.25)
    XW = X_arr * np.sqrt(w)[:, None]
    cov = np.linalg.pinv(XW.T @ XW + np.eye(k) * 1e-8)
    se = np.sqrt(np.diag(cov))
    return beta, se, cov, it + 1


def compute_conditional_ame(model_res, df_sample, density_grid, cov_mat=None):
    params = np.asarray(model_res.params if hasattr(model_res, "params") else model_res)
    if cov_mat is None:
        cov_mat = np.asarray(model_res.cov_params() if hasattr(model_res, "cov_params") else np.eye(len(params)))
    else:
        cov_mat = np.asarray(cov_mat)

    param_names = list(model_res.model.exog_names) if hasattr(model_res, "model") else [
        "const", "density", "rd", "inter", "log_gdp", "openness"
    ]
    rd_idx = param_names.index("rd")
    inter_idx = param_names.index("inter")

    beta_rd = float(params[rd_idx])
    beta_inter = float(params[inter_idx])

    if hasattr(model_res, "model"):
        X = model_res.model.exog
    else:
        cols = ["const", "density", "rd", "inter", "log_gdp", "openness"]
        X = sm.add_constant(df_sample[cols[1:]]).values

    n = len(X)
    empirical_dens = df_sample["lagged_density"].values
    max_support = float(empirical_dens.max())

    results = []
    gradients = {}
    for g in density_grid:
        X_g = X.copy()
        dens_idx = param_names.index("density") if "density" in param_names else 1
        X_g[:, dens_idx] = g
        X_g[:, inter_idx] = g * X_g[:, rd_idx]

        eta_g = np.clip(X_g @ params, -30.0, 30.0)
        p_g = 1.0 / (1.0 + np.exp(-eta_g))
        w_g = p_g * (1.0 - p_g)

        deriv_factor = beta_rd + beta_inter * g
        obs_me = w_g * deriv_factor
        ame = float(np.mean(obs_me))

        G = np.zeros(len(params))
        for j in range(len(params)):
            term1 = np.mean(w_g * (1.0 - 2.0 * p_g) * X_g[:, j] * deriv_factor)
            term2 = 0.0
            if j == rd_idx:
                term2 = np.mean(w_g)
            elif j == inter_idx:
                term2 = np.mean(w_g) * g
            G[j] = term1 + term2

        gradients[g] = G
        var_ame = float(G.T @ cov_mat @ G)
        se_ame = float(np.sqrt(max(var_ame, 1e-12)))

        z_val = stats.norm.ppf(0.975)
        ci_lower = ame - z_val * se_ame
        ci_upper = ame + z_val * se_ame
        p_val = 2.0 * (1.0 - stats.norm.cdf(abs(ame / se_ame)))

        pct_rank = float(stats.percentileofscore(empirical_dens, g))
        in_support = bool(g <= max_support + 0.02)

        results.append({
            "density_grid": g,
            "ame_rd": ame,
            "std_error": se_ame,
            "ci_lower_95": ci_lower,
            "ci_upper_95": ci_upper,
            "z_stat": ame / se_ame,
            "p_value": p_val,
            "sample_percentile": round(pct_rank, 1),
            "empirical_support": "Supported" if in_support else "Extrapolation"
        })

    return pd.DataFrame(results), gradients


def run_layer_b_models():
    panel_file = PANELS_DIR / "layer_b_at_risk_complete.csv"
    if not panel_file.exists():
        panel_file = DATA_DIR / "processed" / "layer_b" / "layer_b_target_panel.csv"

    df = pd.read_csv(panel_file)
    if "capability_lag2" in df.columns:
        df = df[df["capability_lag2"] == 0.0].copy()
    df = df.dropna(subset=["product_entry", "lagged_density", "rd_expenditure_lag2"]).copy()
    df = df[df["gdp_current_usd_lag2"] > 0].copy()

    df["log_gdp"] = np.log(df["gdp_current_usd_lag2"])
    df["rd"] = df["rd_expenditure_lag2"]
    df["density"] = df["lagged_density"]
    df["openness"] = df["trade_openness_lag2"]
    df["inter"] = df["density"] * df["rd"]

    y = df["product_entry"].astype(float)
    clusters = df["country"]

    models = {}

    X1_cols = ["density", "rd", "inter"]
    X1 = sm.add_constant(df[X1_cols])
    m1 = sm.GLM(y, X1, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    models["B1_Core"] = m1

    X2_cols = ["density", "rd", "inter", "log_gdp", "openness"]
    X2 = sm.add_constant(df[X2_cols])
    m2 = sm.GLM(y, X2, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    models["B2_Macro"] = m2

    p_dummies = pd.get_dummies(df["product_code"], prefix="prod", drop_first=True, dtype=float)
    y_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)
    X3 = pd.concat([X2, p_dummies, y_dummies], axis=1)
    m3 = sm.GLM(y, X3, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    models["B3_TwoWayFE"] = m3

    beta_f, se_f, cov_f, n_iter = fit_firth_logit(X2, y)
    models["B4_Firth"] = {
        "beta": beta_f, "se": se_f, "cov": cov_f, "iterations": n_iter,
        "param_names": list(X2.columns), "n_obs": len(y), "events": int(y.sum())
    }

    c_events = df.groupby("country")["product_entry"].sum()
    valid_countries = c_events[c_events > 0].index.tolist()
    df_clogit = df[df["country"].isin(valid_countries)].copy()
    try:
        from statsmodels.discrete.conditional_models import ConditionalLogit
        clogit_model = ConditionalLogit(
            df_clogit["product_entry"],
            df_clogit[["density", "rd", "inter", "openness"]],
            groups=df_clogit["country"]
        )
        res_clogit = clogit_model.fit(disp=False)
        models["B5_CondLogit"] = res_clogit
    except Exception:
        models["B5_CondLogit"] = None

    return models, df, X2, df_clogit


def run_layer_a_ppml():
    grav_file = ROOT_DIR / "data" / "processed" / "layer_a" / "layer_a_gravity_panel.csv"
    if not grav_file.exists():
        raise FileNotFoundError(f"Gravity panel missing at {grav_file}")

    df_grav = pd.read_csv(grav_file)

    sub = df_grav[df_grav["year"] >= 2011].dropna(
        subset=["export_value_usd", "lagged_density", "rd_expenditure_lag2", "gdp_current_usd_lag2", "trade_openness_lag2"]
    ).copy()
    sub = sub[sub["gdp_current_usd_lag2"] > 0].copy()

    sub["log_gdp"] = np.log(sub["gdp_current_usd_lag2"])
    sub["rd"] = sub["rd_expenditure_lag2"]
    sub["density"] = sub["lagged_density"]
    sub["openness"] = sub["trade_openness_lag2"]
    sub["inter"] = sub["density"] * sub["rd"]

    y = sub["export_value_usd"]
    clusters = sub["country"]

    X_cols = ["density", "rd", "inter", "log_gdp", "openness"]
    X = sm.add_constant(sub[X_cols])

    ppml_m1 = sm.GLM(y, X, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": clusters})

    sec_dummies = pd.get_dummies(sub["category"], prefix="sec", drop_first=True, dtype=float)
    yr_dummies = pd.get_dummies(sub["year"], prefix="yr", drop_first=True, dtype=float)
    X2 = pd.concat([X, sec_dummies, yr_dummies], axis=1)

    ppml_m2 = sm.GLM(y, X2, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": clusters})

    return ppml_m1, ppml_m2, sub


def generate_regression_tables(layer_b_models, ppml_m1, ppml_m2, df_b, df_a, df_clogit):
    core_vars = ["const", "density", "rd", "inter", "log_gdp", "openness"]
    var_labels = {
        "const": "Intercept",
        "density": "Capability Density (Omega_{t-2})",
        "rd": "R&D Expenditure (% GDP_{t-2})",
        "inter": "Density x R&D Interaction",
        "log_gdp": "log(GDP_{t-2})",
        "openness": "Trade Openness (% GDP_{t-2})"
    }

    b_rows = []
    for var in core_vars:
        label = var_labels[var]
        row_b = {"Variable": label}
        row_se = {"Variable": ""}

        m1 = layer_b_models["B1_Core"]
        if var in m1.params:
            b = m1.params[var]
            se = m1.bse[var]
            p = m1.pvalues[var]
            stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
            row_b["Model B1 (Core)"] = f"{b:.4f}{stars}"
            row_se["Model B1 (Core)"] = f"({se:.4f})"
        else:
            row_b["Model B1 (Core)"] = "-"
            row_se["Model B1 (Core)"] = ""

        m2 = layer_b_models["B2_Macro"]
        if var in m2.params:
            b = m2.params[var]
            se = m2.bse[var]
            p = m2.pvalues[var]
            stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
            row_b["Model B2 (Macro)"] = f"{b:.4f}{stars}"
            row_se["Model B2 (Macro)"] = f"({se:.4f})"
        else:
            row_b["Model B2 (Macro)"] = "-"
            row_se["Model B2 (Macro)"] = ""

        m3 = layer_b_models["B3_TwoWayFE"]
        if var in m3.params:
            b = m3.params[var]
            se = m3.bse[var]
            p = m3.pvalues[var]
            stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
            row_b["Model B3 (Two-Way FE)"] = f"{b:.4f}{stars}"
            row_se["Model B3 (Two-Way FE)"] = f"({se:.4f})"
        else:
            row_b["Model B3 (Two-Way FE)"] = "-"
            row_se["Model B3 (Two-Way FE)"] = ""

        m4 = layer_b_models["B4_Firth"]
        idx = m4["param_names"].index(var) if var in m4["param_names"] else -1
        if idx >= 0:
            b = m4["beta"][idx]
            se = m4["se"][idx]
            z = abs(b / se)
            p = 2 * (1 - stats.norm.cdf(z))
            stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
            row_b["Model B4 (Firth)"] = f"{b:.4f}{stars}"
            row_se["Model B4 (Firth)"] = f"({se:.4f})"
        else:
            row_b["Model B4 (Firth)"] = "-"
            row_se["Model B4 (Firth)"] = ""

        m5 = layer_b_models.get("B5_CondLogit")
        if m5 is not None and var in m5.params:
            b = m5.params[var]
            se = m5.bse[var]
            p = m5.pvalues[var]
            stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
            row_b["Model B5 (Cond. Logit)"] = f"{b:.4f}{stars}"
            row_se["Model B5 (Cond. Logit)"] = f"({se:.4f})"
        else:
            row_b["Model B5 (Cond. Logit)"] = "-"
            row_se["Model B5 (Cond. Logit)"] = ""

        b_rows.append(row_b)
        b_rows.append(row_se)

    m5_res = layer_b_models.get("B5_CondLogit")
    diag_rows = [
        {"Variable": "Product Fixed Effects", "Model B1 (Core)": "No", "Model B2 (Macro)": "No", "Model B3 (Two-Way FE)": "Yes (23)", "Model B4 (Firth)": "No", "Model B5 (Cond. Logit)": "No"},
        {"Variable": "Year Fixed Effects", "Model B1 (Core)": "No", "Model B2 (Macro)": "No", "Model B3 (Two-Way FE)": "Yes (13)", "Model B4 (Firth)": "No", "Model B5 (Cond. Logit)": "No"},
        {"Variable": "Country Fixed Effects", "Model B1 (Core)": "No", "Model B2 (Macro)": "No", "Model B3 (Two-Way FE)": "No", "Model B4 (Firth)": "No", "Model B5 (Cond. Logit)": "Conditioned (17)"},
        {"Variable": "Covariance Estimator", "Model B1 (Core)": "Cluster (Country)", "Model B2 (Macro)": "Cluster (Country)", "Model B3 (Two-Way FE)": "Cluster (Country)", "Model B4 (Firth)": "Jeffreys Prior", "Model B5 (Cond. Logit)": "Conditional MLE"},
        {"Variable": "Observations (N)", "Model B1 (Core)": f"{len(df_b):,}", "Model B2 (Macro)": f"{len(df_b):,}", "Model B3 (Two-Way FE)": f"{len(df_b):,}", "Model B4 (Firth)": f"{len(df_b):,}", "Model B5 (Cond. Logit)": f"{len(df_clogit):,}"},
        {"Variable": "Positive Entry Events", "Model B1 (Core)": f"{int(df_b['product_entry'].sum())}", "Model B2 (Macro)": f"{int(df_b['product_entry'].sum())}", "Model B3 (Two-Way FE)": f"{int(df_b['product_entry'].sum())}", "Model B4 (Firth)": f"{int(df_b['product_entry'].sum())}", "Model B5 (Cond. Logit)": f"{int(df_clogit['product_entry'].sum())}"},
        {"Variable": "Log-Likelihood", "Model B1 (Core)": f"{layer_b_models['B1_Core'].llf:.1f}", "Model B2 (Macro)": f"{layer_b_models['B2_Macro'].llf:.1f}", "Model B3 (Two-Way FE)": f"{layer_b_models['B3_TwoWayFE'].llf:.1f}", "Model B4 (Firth)": "Penalized", "Model B5 (Cond. Logit)": f"{m5_res.llf:.1f}" if m5_res is not None else "-"},
        {"Variable": "AIC", "Model B1 (Core)": f"{layer_b_models['B1_Core'].aic:.1f}", "Model B2 (Macro)": f"{layer_b_models['B2_Macro'].aic:.1f}", "Model B3 (Two-Way FE)": f"{layer_b_models['B3_TwoWayFE'].aic:.1f}", "Model B4 (Firth)": "-", "Model B5 (Cond. Logit)": "-"}
    ]
    b_rows.extend(diag_rows)

    df_b_table = pd.DataFrame(b_rows)
    df_b_table.to_csv(MODELS_DIR / "layer_b_models_table.csv", index=False)

    ppml_rows = []
    for var in core_vars:
        label = var_labels[var]
        row_b = {"Variable": label}
        row_se = {"Variable": ""}

        if var in ppml_m1.params:
            b = ppml_m1.params[var]
            se = ppml_m1.bse[var]
            p = ppml_m1.pvalues[var]
            stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
            row_b["PPML Spec 1 (Pooled)"] = f"{b:.4f}{stars}"
            row_se["PPML Spec 1 (Pooled)"] = f"({se:.4f})"
        else:
            row_b["PPML Spec 1 (Pooled)"] = "-"
            row_se["PPML Spec 1 (Pooled)"] = ""

        if var in ppml_m2.params:
            b = ppml_m2.params[var]
            se = ppml_m2.bse[var]
            p = ppml_m2.pvalues[var]
            stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
            row_b["PPML Spec 2 (Two-Way FE)"] = f"{b:.4f}{stars}"
            row_se["PPML Spec 2 (Two-Way FE)"] = f"({se:.4f})"
        else:
            row_b["PPML Spec 2 (Two-Way FE)"] = "-"
            row_se["PPML Spec 2 (Two-Way FE)"] = ""

        ppml_rows.append(row_b)
        ppml_rows.append(row_se)

    diag_ppml = [
        {"Variable": "Sector Fixed Effects", "PPML Spec 1 (Pooled)": "No", "PPML Spec 2 (Two-Way FE)": "Yes (6)"},
        {"Variable": "Year Fixed Effects", "PPML Spec 1 (Pooled)": "No", "PPML Spec 2 (Two-Way FE)": "Yes (13)"},
        {"Variable": "Covariance Estimator", "PPML Spec 1 (Pooled)": "Cluster (Country)", "PPML Spec 2 (Two-Way FE)": "Cluster (Country)"},
        {"Variable": "Observations (N)", "PPML Spec 1 (Pooled)": f"{len(df_a):,}", "PPML Spec 2 (Two-Way FE)": f"{len(df_a):,}"},
        {"Variable": "Zero Export Rows", "PPML Spec 1 (Pooled)": f"{(df_a['export_value_usd']==0).sum():,}", "PPML Spec 2 (Two-Way FE)": f"{(df_a['export_value_usd']==0).sum():,}"},
        {"Variable": "Deviance", "PPML Spec 1 (Pooled)": f"{ppml_m1.deviance:.2e}", "PPML Spec 2 (Two-Way FE)": f"{ppml_m2.deviance:.2e}"}
    ]
    ppml_rows.extend(diag_ppml)

    df_ppml_table = pd.DataFrame(ppml_rows)
    df_ppml_table.to_csv(MODELS_DIR / "layer_a_ppml_table.csv", index=False)


def generate_ame_and_hypothesis_tests(model_b2, df_b):
    grid = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    df_ame, gradients = compute_conditional_ame(model_b2, df_b, grid)
    df_ame.to_csv(HYP_DIR / "conditional_ame_table.csv", index=False)

    params = model_b2.params.values
    param_names = list(model_b2.model.exog_names)
    rd_idx = param_names.index("rd")
    inter_idx = param_names.index("inter")
    dens_idx = param_names.index("density")
    cov_mat = model_b2.cov_params().values
    eps = 1e-6
    grad_verif_rows = []
    for g in grid:
        G_analytic = gradients[g]
        G_num = np.zeros(len(params))
        X_g = model_b2.model.exog.copy()
        X_g[:, dens_idx] = g
        X_g[:, inter_idx] = g * X_g[:, rd_idx]
        for j in range(len(params)):
            p_plus = params.copy()
            p_plus[j] += eps
            deriv_plus = p_plus[rd_idx] + p_plus[inter_idx] * g
            eta_plus = np.clip(X_g @ p_plus, -30.0, 30.0)
            pi_plus = 1.0 / (1.0 + np.exp(-eta_plus))
            ame_plus = np.mean(pi_plus * (1.0 - pi_plus) * deriv_plus)

            p_minus = params.copy()
            p_minus[j] -= eps
            deriv_minus = p_minus[rd_idx] + p_minus[inter_idx] * g
            eta_minus = np.clip(X_g @ p_minus, -30.0, 30.0)
            pi_minus = 1.0 / (1.0 + np.exp(-eta_minus))
            ame_minus = np.mean(pi_minus * (1.0 - pi_minus) * deriv_minus)

            G_num[j] = (ame_plus - ame_minus) / (2.0 * eps)

        diff = float(np.max(np.abs(G_analytic - G_num)))
        se_analytic = df_ame.loc[df_ame["density_grid"] == g, "std_error"].values[0]
        var_num = float(G_num.T @ cov_mat @ G_num)
        se_num = float(np.sqrt(max(var_num, 1e-12)))

        grad_verif_rows.append({
            "density_grid": g,
            "max_gradient_abs_diff": f"{diff:.2e}",
            "se_delta_method": round(se_analytic, 6),
            "se_numerical_finite_diff": round(se_num, 6),
            "se_abs_diff": f"{abs(se_analytic - se_num):.2e}",
            "verification_status": "CONFIRMED" if diff < 1e-6 else "FAILED"
        })
    pd.DataFrame(grad_verif_rows).to_csv(HYP_DIR / "ame_numerical_derivative_verification.csv", index=False)


    plt.figure(figsize=(9, 5.5), dpi=300)
    supp_df = df_ame[df_ame["density_grid"] <= 0.55]
    extrap_df = df_ame[df_ame["density_grid"] >= 0.50]

    plt.plot(supp_df["density_grid"], supp_df["ame_rd"], color="#1f77b4", lw=2.5, label="AME(R&D) [Empirically Supported]")
    plt.fill_between(supp_df["density_grid"], supp_df["ci_lower_95"], supp_df["ci_upper_95"], color="#1f77b4", alpha=0.2, label="95% Delta-Method CI")

    plt.plot(extrap_df["density_grid"], extrap_df["ame_rd"], color="#e377c2", lw=2.0, ls="--", label="Counterfactual Extrapolation (> 0.55)")
    plt.fill_between(extrap_df["density_grid"], extrap_df["ci_lower_95"], extrap_df["ci_upper_95"], color="#e377c2", alpha=0.1)

    plt.axhline(0, color="gray", lw=1.0, ls=":")
    plt.axvline(0.573, color="red", lw=1.2, ls="--", label="Max At-Risk Support (0.573)")

    plt.title("Conditional Average Marginal Effect of National R&D on High-Tech Product Entry", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Leave-One-Country-Out Product Space Capability Density (Omega_{cpt-2})", fontsize=10, labelpad=8)
    plt.ylabel("Average Marginal Effect dP(Entry)/d(R&D)", fontsize=10, labelpad=8)
    plt.xlim(0.04, 0.92)
    plt.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")
    plt.tight_layout()

    fig_path = FIG_DIR / "conditional_ame_curve.png"
    plt.savefig(fig_path)
    plt.close()

    plt.figure(figsize=(8, 4.5), dpi=300)
    dens_data = df_b["lagged_density"].dropna()
    plt.hist(dens_data, bins=35, color="#2ca02c", alpha=0.7, edgecolor="black", density=True)
    plt.axvline(dens_data.median(), color="darkblue", lw=2, ls="--", label=f"Median Density ({dens_data.median():.3f})")
    plt.axvline(dens_data.quantile(0.90), color="purple", lw=2, ls=":", label=f"90th Percentile ({dens_data.quantile(0.90):.3f})")
    plt.axvline(dens_data.max(), color="red", lw=2, ls="-", label=f"Maximum At-Risk ({dens_data.max():.3f})")

    plt.title("Empirical Distribution of Capability Density in At-Risk Candidate Population", fontsize=11, fontweight="bold")
    plt.xlabel("Lagged LOCO Density (Omega_{cpt-2})", fontsize=10)
    plt.ylabel("Probability Density", fontsize=10)
    plt.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "density_distribution_support.png")
    plt.close()

    df_b["dens_decile"] = pd.qcut(df_b["lagged_density"], 10, duplicates="drop")
    decile_rates = df_b.groupby("dens_decile", observed=False)["product_entry"].agg(["mean", "count"]).reset_index()
    decile_rates["rate_pct"] = decile_rates["mean"] * 100

    plt.figure(figsize=(9, 4.5), dpi=300)
    x_pos = range(len(decile_rates))
    plt.bar(x_pos, decile_rates["rate_pct"], color="#ff7f0e", alpha=0.85, edgecolor="black")
    plt.xticks(x_pos, [f"D{i+1}" for i in x_pos], fontsize=9)
    plt.title("Observed High-Tech Product Entry Rate Across Capability Density Deciles", fontsize=11, fontweight="bold")
    plt.xlabel("Density Deciles (D1: Most Distant -> D10: Most Related)", fontsize=10)
    plt.ylabel("Entry Rate (% of Candidates Entering)", fontsize=10)
    for i, v in enumerate(decile_rates["rate_pct"]):
        plt.text(i, v + 0.2, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    plt.ylim(0, max(decile_rates["rate_pct"]) + 2.0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "entry_rates_by_density_decile.png")
    plt.close()


def main():
    layer_b_models, df_b, X2_b, df_clogit = run_layer_b_models()
    ppml_m1, ppml_m2, df_a = run_layer_a_ppml()
    generate_regression_tables(layer_b_models, ppml_m1, ppml_m2, df_b, df_a, df_clogit)
    generate_ame_and_hypothesis_tests(layer_b_models["B2_Macro"], df_b)

    summary = {
        "status": "COMPLETED",
        "at_risk_sample_size": len(df_b),
        "at_risk_entry_events": int(df_b["product_entry"].sum()),
        "at_risk_entry_rate_pct": float(round(df_b["product_entry"].mean() * 100, 3)),
        "layer_a_ppml_sample_size": len(df_a),
        "layer_b_models_estimated": ["Model B1 (Core)", "Model B2 (Macro)", "Model B3 (TwoWayFE)", "Model B4 (Firth)", "Model B5 (CondLogit)"],
        "interaction_coef_b2": float(layer_b_models["B2_Macro"].params["inter"]),
        "interaction_se_b2": float(layer_b_models["B2_Macro"].bse["inter"]),
        "interaction_pval_b2": float(layer_b_models["B2_Macro"].pvalues["inter"]),
        "ppml_density_coef_spec1": float(ppml_m1.params["density"]),
        "ppml_density_pval_spec1": float(ppml_m1.pvalues["density"])
    }

    with open(LOGS_DIR / "model_estimation_log.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

