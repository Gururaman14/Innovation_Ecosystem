import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from scipy.stats import norm


def run_hdfe_ppml_estimation(df: Optional[pd.DataFrame] = None, repository: Optional[Any] = None, max_iter: int = 25, tol: float = 1e-6, quiet: bool = False) -> Dict[str, Any]:
    if df is not None:
        raw_df = df.copy()
    elif repository is not None:
        raw_df = repository.get_layer_a_gravity_panel() if hasattr(type(repository), "get_layer_a_gravity_panel") else repository.get_gravity_panel()
    else:
        raw_df = pd.read_csv("data/processed/layer_a/layer_a_gravity_panel.csv")

    sub = raw_df[raw_df["year"] >= 2011].dropna(subset=["export_value_usd", "lagged_density", "rd_expenditure_lag2", "gdp_current_usd_lag2", "trade_openness_lag2"]).copy()
    sub = sub[sub["gdp_current_usd_lag2"] > 0].copy()

    sub["log_gdp"] = np.log(sub["gdp_current_usd_lag2"])
    sub["rd"] = sub["rd_expenditure_lag2"]
    sub["density"] = sub["lagged_density"]
    sub["openness"] = sub["trade_openness_lag2"]
    sub["inter"] = sub["density"] * sub["rd"]
    sub["cp_pair"] = sub["country"].astype(str) + "_" + sub["product_code"].astype(str)

    pair_totals = sub.groupby("cp_pair")["export_value_usd"].sum()
    valid_pairs = set(pair_totals[pair_totals > 0].index)
    separated_count = int((pair_totals == 0).sum())
    sub_clean = sub[sub["cp_pair"].isin(valid_pairs)].copy().reset_index(drop=True)

    X_vars = ["density", "rd", "inter", "log_gdp", "openness"]
    X_mat = sub_clean[X_vars].values
    y = sub_clean["export_value_usd"].values
    countries = sub_clean["country"].values

    pair_codes, pair_uniques = pd.factorize(sub_clean["cp_pair"])
    year_codes, year_uniques = pd.factorize(sub_clean["year"])
    n_obs, n_pairs, n_years, n_vars = len(y), len(pair_uniques), len(year_uniques), len(X_vars)

    D_pair = sp.csr_matrix((np.ones(n_obs), (np.arange(n_obs), pair_codes)), shape=(n_obs, n_pairs))
    valid_y = year_codes > 0
    D_year = sp.csr_matrix((np.ones(valid_y.sum()), (np.arange(n_obs)[valid_y], year_codes[valid_y] - 1)), shape=(n_obs, max(n_years - 1, 1)))
    M = sp.hstack([sp.csr_matrix(X_mat), D_pair, D_year], format="csr") if n_years > 1 else sp.hstack([sp.csr_matrix(X_mat), D_pair], format="csr")

    eta = np.log(np.maximum(y, 1.0))
    if not quiet:
        print("Starting IRLS loop for PPML with Country-Product FE + Year FE...")
    deviance_prev = np.inf
    dev = np.inf
    mu = np.exp(np.clip(eta, -20, 25))
    w = np.clip(mu, 1e-8, 1e12)
    coefs = np.zeros(M.shape[1])

    for it in range(max_iter):
        eta = np.clip(eta, -20, 25)
        mu = np.exp(eta)
        dev = float(2.0 * np.sum(np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu) - (y - mu), mu)))
        dev_diff = abs(deviance_prev - dev)
        if not quiet:
            print(f"Iter {it+1:2d}: Deviance = {dev:.4e}, Dev change = {dev_diff:.4e}")
        if it > 0 and dev_diff < tol * max(dev, 1.0):
            if not quiet:
                print("Converged!")
            break
        deviance_prev = dev
        w = np.clip(mu, 1e-8, 1e12)
        z = eta + (y - mu) / w
        W_sqrt = np.sqrt(w)
        coefs = lsqr(sp.diags(W_sqrt) @ M, z * W_sqrt, atol=1e-8, btol=1e-8, iter_lim=1000, show=False)[0]
        eta = M @ coefs

    beta = coefs[:n_vars]
    W_sqrt = np.sqrt(w)
    D = sp.hstack([D_pair, D_year], format="csr") if n_years > 1 else D_pair
    D_w = sp.diags(W_sqrt) @ D

    X_star = np.zeros_like(X_mat)
    for j in range(n_vars):
        xj_w = X_mat[:, j] * W_sqrt
        res_j = lsqr(D_w, xj_w, atol=1e-8, btol=1e-8, iter_lim=1000)
        X_star[:, j] = (xj_w - D_w @ res_j[0]) / W_sqrt

    H_inv = np.linalg.pinv((X_star.T * w) @ X_star)
    u = y - mu
    G_clusters = np.unique(countries)
    G = len(G_clusters)
    meat = np.zeros((n_vars, n_vars))
    for g in G_clusters:
        idx_g = (countries == g)
        score_g = (X_star[idx_g] * u[idx_g, None]).sum(axis=0)
        meat += np.outer(score_g, score_g)

    dof_denom = max(n_obs - (n_vars + n_pairs + max(n_years - 1, 0)), 1)
    adj = (G / max(G - 1.0, 1.0)) * ((n_obs - 1.0) / dof_denom) if G > 1 else 1.0
    vcov = adj * (H_inv @ meat @ H_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        p_vals = np.where(se > 0, 2.0 * (1.0 - norm.cdf(np.abs(beta / se))), np.nan)

    if not quiet:
        print(f"\nFinal Deviance: {dev:.4e}")
        for var, b, s, p in zip(X_vars, beta, se, p_vals):
            print(f"  {var:10s}: b={b:.4f}, se={s:.4f}, p={p:.4f}, 95% CI=[{b - 1.96 * s:.4f}, {b + 1.96 * s:.4f}]")

    return {
        "n_obs": int(n_obs),
        "separated_dyads_dropped": separated_count,
        "active_pairs": int(n_pairs),
        "years_n": int(n_years),
        "deviance": float(dev),
        "coefficients": {v: float(b) for v, b in zip(X_vars, beta)},
        "se": {v: float(s) for v, s in zip(X_vars, se)},
        "p_values": {v: (None if np.isnan(p) else float(p)) for v, p in zip(X_vars, p_vals)},
    }

if __name__ == "__main__":
    run_hdfe_ppml_estimation()
