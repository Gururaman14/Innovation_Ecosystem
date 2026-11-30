import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
import time

grav_file = 'data/processed/layer_a/layer_a_gravity_panel.csv'
df = pd.read_csv(grav_file)
sub = df[df['year'] >= 2011].dropna(
    subset=['export_value_usd', 'lagged_density', 'rd_expenditure_lag2', 'gdp_current_usd_lag2', 'trade_openness_lag2']
).copy()
sub = sub[sub['gdp_current_usd_lag2'] > 0].copy()

sub['log_gdp'] = np.log(sub['gdp_current_usd_lag2'])
sub['rd'] = sub['rd_expenditure_lag2']
sub['density'] = sub['lagged_density']
sub['openness'] = sub['trade_openness_lag2']
sub['inter'] = sub['density'] * sub['rd']
sub['cp_pair'] = sub['country'] + '_' + sub['product_code'].astype(str)

# Complete separation drop
pair_totals = sub.groupby('cp_pair')['export_value_usd'].sum()
valid_pairs = set(pair_totals[pair_totals > 0].index)
sub_clean = sub[sub['cp_pair'].isin(valid_pairs)].copy().reset_index(drop=True)

X_vars = ['density', 'rd', 'inter', 'log_gdp', 'openness']
X_mat = sub_clean[X_vars].values
y = sub_clean['export_value_usd'].values
countries = sub_clean['country'].values

pair_codes, pair_uniques = pd.factorize(sub_clean['cp_pair'])
year_codes, year_uniques = pd.factorize(sub_clean['year'])
n_obs = len(y)
n_pairs = len(pair_uniques)
n_years = len(year_uniques)
n_vars = len(X_vars)

# Design matrix
row_ind_p = np.arange(n_obs)
col_ind_p = pair_codes
D_pair = sp.csr_matrix((np.ones(n_obs), (row_ind_p, col_ind_p)), shape=(n_obs, n_pairs))

row_ind_y = np.arange(n_obs)
col_ind_y = year_codes - 1
valid_y = year_codes > 0
D_year = sp.csr_matrix((np.ones(valid_y.sum()), (row_ind_y[valid_y], col_ind_y[valid_y])), shape=(n_obs, n_years - 1))

M = sp.hstack([sp.csr_matrix(X_mat), D_pair, D_year], format='csr')

# Initial eta
eta = np.log(np.maximum(y, 1.0))

print("Starting IRLS loop for PPML with Country-Product FE + Year FE...")
max_iter = 25
tol = 1e-6
deviance_prev = np.inf

for it in range(max_iter):
    t0 = time.time()
    eta = np.clip(eta, -20, 25)
    mu = np.exp(eta)
    
    # Deviance
    dev = 2.0 * np.sum(np.where(y > 0, y * np.log(y / mu) - (y - mu), mu))
    dev_diff = abs(deviance_prev - dev)
    
    print(f"Iter {it+1:2d}: Deviance = {dev:.4e}, Dev change = {dev_diff:.4e}")
    if it > 0 and dev_diff < tol * dev:
        print("Converged!")
        break
    deviance_prev = dev
    
    w = np.clip(mu, 1e-8, 1e12)
    z = eta + (y - mu) / w
    
    W_sqrt = np.sqrt(w)
    M_w = sp.diags(W_sqrt) @ M
    z_w = z * W_sqrt
    
    res = lsqr(M_w, z_w, atol=1e-8, btol=1e-8, iter_lim=1000, show=False)
    coefs = res[0]
    eta = M @ coefs

print(f"\nFinal Deviance: {dev:.4e}")
beta = coefs[:n_vars]
for var, b in zip(X_vars, beta):
    print(f"  {var}: {b:.6f}")

# Compute cluster-robust standard errors via FWL projection
print("\nComputing Cluster-Robust Standard Errors via FWL...")
W_sqrt = np.sqrt(w)
D = sp.hstack([D_pair, D_year], format='csr')
D_w = sp.diags(W_sqrt) @ D

# Project each column of X onto D_w
X_star = np.zeros_like(X_mat)
for j in range(n_vars):
    xj_w = X_mat[:, j] * W_sqrt
    res_j = lsqr(D_w, xj_w, atol=1e-8, btol=1e-8, iter_lim=1000)
    # Residual
    X_star[:, j] = (xj_w - D_w @ res_j[0]) / W_sqrt

# Bread: (X*^T W X*)^(-1)
H_star = (X_star.T * w) @ X_star
H_inv = np.linalg.inv(H_star)

# Meat: clustered by country
u = y - mu
G_clusters = np.unique(countries)
G = len(G_clusters)
meat = np.zeros((n_vars, n_vars))
for g in G_clusters:
    idx_g = (countries == g)
    score_g = (X_star[idx_g] * u[idx_g, None]).sum(axis=0)
    meat += np.outer(score_g, score_g)

# Small sample adjustment: G/(G-1) * (N-1)/(N-K)
adj = (G / (G - 1.0)) * ((n_obs - 1.0) / (n_obs - (n_vars + n_pairs + n_years - 1.0)))
vcov = adj * (H_inv @ meat @ H_inv)
se = np.sqrt(np.diag(vcov))
p_vals = 2.0 * (1.0 - pd.Series(abs(beta / se)).apply(lambda x: pd.Series(x).pipe(lambda s: float(sp.stats.norm.cdf(s)) if hasattr(sp, 'stats') else 0.5)))

from scipy.stats import norm
p_vals = 2.0 * (1.0 - norm.cdf(abs(beta / se)))

print("\n=== PPML with Country-Product FE + Year FE Results ===")
for var, b, s, p in zip(X_vars, beta, se, p_vals):
    ci_l = b - 1.96 * s
    ci_u = b + 1.96 * s
    print(f"  {var:10s}: b={b:.4f}, se={s:.4f}, p={p:.4f}, 95% CI=[{ci_l:.4f}, {ci_u:.4f}]")
