import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from config import RESULTS_DIR, RAW_DIR, PROCESSED_DIR

RESULTS_W6 = RESULTS_DIR / "robustness"
PANELS_DIR = RESULTS_W6 / "panels"

WDI_PATH = RAW_DIR / "wdi" / "wdi_raw_wide.csv"
LAYER_A_FILE = PROCESSED_DIR / "layer_a" / "layer_a_capability_panel.csv"


def calculate_capability(df, rca_col='rca', threshold=1.0):
    data = df.copy()
    data['capability'] = np.where(
        data[rca_col].isna(),
        np.nan,
        np.where(data[rca_col] >= threshold, 1.0, 0.0)
    )
    return data


def calculate_loco_proximity(df, year, country_col='country',
                             product_col='product_code',
                             capability_col='capability'):
    sub = df[df['year'] == year].copy()
    if sub.empty:
        return {}

    pivot = sub.pivot(
        index=country_col,
        columns=product_col,
        values=capability_col
    ).fillna(0.0)

    countries = list(pivot.index)
    products = list(pivot.columns)
    loco_proximities = {}

    for focal_country in countries:
        ref_matrix = pivot.drop(index=focal_country).values
        co_occur = ref_matrix.T @ ref_matrix
        ubiquity = np.diag(co_occur)
        max_ubiq = np.maximum(ubiquity[:, None], ubiquity[None, :])

        with np.errstate(divide='ignore', invalid='ignore'):
            phi = np.where(max_ubiq > 0, co_occur / max_ubiq, 0.0)

        np.fill_diagonal(phi, 1.0)
        phi = np.clip(phi, 0.0, 1.0)

        loco_proximities[focal_country] = pd.DataFrame(
            phi, index=products, columns=products
        )

    return loco_proximities


def calculate_density(df, target_products, year,
                      country_col='country',
                      product_col='product_code',
                      capability_col='capability'):
    loco_dict = calculate_loco_proximity(
        df, year, country_col, product_col, capability_col
    )

    if not loco_dict:
        return pd.DataFrame()

    sub = df[df['year'] == year]
    pivot = sub.pivot(
        index=country_col,
        columns=product_col,
        values=capability_col
    ).fillna(0.0)

    all_products = list(pivot.columns)
    rows = []

    for country, phi_df in loco_dict.items():
        if country not in pivot.index:
            continue

        c_caps = pivot.loc[country]

        for target in target_products:
            if target not in phi_df.index:
                continue

            neigh_prods = [
                p for p in all_products
                if p != target and p in phi_df.columns
            ]

            if not neigh_prods:
                omega = 0.0
            else:
                proximities = phi_df.loc[target, neigh_prods].values
                caps = c_caps[neigh_prods].values
                denom = np.sum(proximities)
                omega = (
                    float(np.sum(caps * proximities) / denom)
                    if denom > 0 else 0.0
                )

            rows.append({
                'country': country,
                'year': year,
                'product_code': target,
                'density': float(np.clip(omega, 0.0, 1.0))
            })

    return pd.DataFrame(rows)


def calculate_all_densities(df, target_products, years=None):
    if years is None:
        years = sorted(df['year'].dropna().unique().astype(int).tolist())

    all_dfs = []

    for yr in years:
        res = calculate_density(df, target_products, yr)
        if not res.empty:
            all_dfs.append(res)

    if not all_dfs:
        return pd.DataFrame()

    return pd.concat(all_dfs, ignore_index=True)


def compute_ame_and_contrast(
    mod, sub,
    dens_grid=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5),
    contrast_pair=(0.1, 0.5)
):
    params = mod.params.values
    cov_mat = mod.cov_params().values
    names = list(mod.model.exog_names)

    rd_idx = names.index('rd')
    inter_idx = names.index('inter')
    dens_idx = names.index('density')

    beta_rd = params[rd_idx]
    beta_inter = params[inter_idx]

    X = mod.model.exog
    empirical_dens = sub['density'].values
    max_support = float(np.max(empirical_dens))
    min_support = float(np.min(empirical_dens))

    grid_results = []
    grads = {}
    z_crit = stats.norm.ppf(0.975)

    for g in dens_grid:
        X_g = X.copy()
        X_g[:, dens_idx] = g
        X_g[:, inter_idx] = g * X_g[:, rd_idx]

        eta_g = np.clip(X_g @ params, -30.0, 30.0)
        p_g = 1.0 / (1.0 + np.exp(-eta_g))
        w_g = p_g * (1.0 - p_g)

        factor = beta_rd + beta_inter * g
        ame = float(np.mean(w_g * factor))

        G = np.zeros(len(params))

        for j in range(len(params)):
            t1 = np.mean(
                w_g * (1.0 - 2.0 * p_g) * X_g[:, j] * factor
            )
            t2 = 0.0

            if j == rd_idx:
                t2 = np.mean(w_g)
            elif j == inter_idx:
                t2 = np.mean(w_g) * g

            G[j] = t1 + t2

        grads[g] = G

        var_ame = float(G.T @ cov_mat @ G)
        se = float(np.sqrt(max(var_ame, 1e-12)))
        z_stat = ame / se
        p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))
        pct_rank = float(stats.percentileofscore(empirical_dens, g))

        grid_results.append({
            'density': g,
            'ame_rd': ame,
            'se': se,
            'ci_lower': ame - z_crit * se,
            'ci_upper': ame + z_crit * se,
            'z_stat': z_stat,
            'p_value': p_val,
            'sample_percentile': round(pct_rank, 1),
            'in_support': bool(
                g >= min_support - 0.02 and
                g <= max_support + 0.02
            )
        })

    g_low, g_high = contrast_pair
    G_diff = grads[g_high] - grads[g_low]

    ame_low = [
        r['ame_rd'] for r in grid_results
        if abs(r['density'] - g_low) < 1e-05
    ][0]

    ame_high = [
        r['ame_rd'] for r in grid_results
        if abs(r['density'] - g_high) < 1e-05
    ][0]

    diff = ame_high - ame_low
    se_diff = float(
        np.sqrt(max(G_diff.T @ cov_mat @ G_diff, 1e-12))
    )

    z_diff = diff / se_diff
    p_diff = 2.0 * (1.0 - stats.norm.cdf(abs(z_diff)))

    contrast_res = {
        'contrast_ame_050_minus_010': diff,
        'contrast_se': se_diff,
        'contrast_z': z_diff,
        'contrast_p': p_diff
    }

    return pd.DataFrame(grid_results), contrast_res


def main():
    print('=== Starting Priority 2.2: RCA Capability-Measure Sensitivity Analysis ===')

    if not LAYER_A_FILE.exists() or not WDI_PATH.exists():
        print(f'Missing required input files: {LAYER_A_FILE} or {WDI_PATH}')
        print('Please run scripts/prepare_data.py and scripts/collect_data.py first.')
        return

    PANELS_DIR.mkdir(parents=True, exist_ok=True)

    df_a = pd.read_csv(LAYER_A_FILE, dtype={'product_code': str})
    df_a['product_code'] = df_a['product_code'].astype(str).str.zfill(4)

    target_prods = sorted(
        df_a[df_a['is_target'] == 1]['product_code'].unique()
    )

    df_wdi = pd.read_csv(WDI_PATH)

    thresholds = [0.8, 1.0, 1.2]
    density_dfs = {}
    density_dist_records = []

    for thresh in thresholds:
        print(
            f'\nRebuilding Capability Matrix & Density for RCA >= {thresh:.1f} ...'
        )

        cap_df = calculate_capability(
            df_a, rca_col='rca', threshold=thresh
        )

        dens_file = PANELS_DIR / f'loco_density_rca_{thresh:.1f}.csv'

        print(
            f'  Calculating LOCO densities for {len(target_prods)} target products across all years...'
        )

        dens_df = calculate_all_densities(cap_df, target_prods)
        dens_df['product_code'] = dens_df['product_code'].astype(str).str.zfill(4)
        dens_df.to_csv(dens_file, index=False)

        print(
            f'  Saved recalculated density to {dens_file.name} ({len(dens_df)} rows)'
        )

        density_dfs[thresh] = dens_df
        d_vals = dens_df['density'].values

        density_dist_records.append({
            'RCA_Threshold': thresh,
            'Total_Rows': len(d_vals),
            'Mean_Density': round(float(np.mean(d_vals)), 4),
            'Std_Density': round(float(np.std(d_vals)), 4),
            'Median_Density': round(float(np.median(d_vals)), 4),
            'Min_Density': round(float(np.min(d_vals)), 4),
            'P10_Density': round(float(np.percentile(d_vals, 10)), 4),
            'P25_Density': round(float(np.percentile(d_vals, 25)), 4),
            'P75_Density': round(float(np.percentile(d_vals, 75)), 4),
            'P90_Density': round(float(np.percentile(d_vals, 90)), 4),
            'Max_Density': round(float(np.max(d_vals)), 4)
        })

    df_dist = pd.DataFrame(density_dist_records)
    df_dist.to_csv(
        RESULTS_W6 / 'density_distribution_comparison.csv',
        index=False
    )

    print(
        '\nSaved density distribution comparison to results/week6/density_distribution_comparison.csv'
    )

    sample_flow_records = []
    regression_records = []
    ame_grid_records = []

    model_specs = [
        ('Dual_RCA_0.8', 'Dual', 0.8, 0.8),
        ('Baseline_RCA_1.0', 'Baseline / Dual', 1.0, 1.0),
        ('Dual_RCA_1.2', 'Dual', 1.2, 1.2),
        ('Outcome_Only_RCA_0.8', 'Outcome_Only', 0.8, 1.0),
        ('Outcome_Only_RCA_1.2', 'Outcome_Only', 1.2, 1.0),
        ('Density_Only_RCA_0.8', 'Density_Only', 1.0, 0.8),
        ('Density_Only_RCA_1.2', 'Density_Only', 1.0, 1.2)
    ]

    for spec_label, spec_type, th_out, th_dens in model_specs:
        print(
            f'\nEstimating Specification: {spec_label} (Outcome theta={th_out:.1f}, Density theta={th_dens:.1f})'
        )

        cap_df = calculate_capability(
            df_a, rca_col='rca', threshold=th_out
        )

        targets = cap_df[cap_df['is_target'] == 1].copy()

        donor_cap = targets[
            ['country', 'year', 'product_code', 'capability']
        ].copy()

        donor_cap['year'] = donor_cap['year'] + 2
        donor_cap = donor_cap.rename(
            columns={'capability': 'capability_lag2'}
        )

        m = targets.merge(
            donor_cap,
            on=['country', 'year', 'product_code'],
            how='left'
        )

        valid_cap = (
            m['capability_lag2'].notna() &
            m['capability'].notna()
        )

        m['product_entry'] = np.where(
            valid_cap &
            (m['capability_lag2'] == 0.0) &
            (m['capability'] == 1.0),
            1.0,
            np.where(
                valid_cap &
                (m['capability_lag2'] == 0.0) &
                (m['capability'] == 0.0),
                0.0,
                np.nan
            )
        )

        dens_source = density_dfs[th_dens]

        donor_dens = dens_source[
            ['country', 'year', 'product_code', 'density']
        ].copy()

        donor_dens['year'] = donor_dens['year'] + 2
        donor_dens = donor_dens.rename(
            columns={'density': 'density_lag2'}
        )

        m = m.merge(
            donor_dens,
            on=['country', 'year', 'product_code'],
            how='left'
        )

        c_col = (
            'country_code'
            if 'country_code' in df_wdi.columns
            else 'country'
        )

        donor_wdi = df_wdi.copy()
        donor_wdi['year'] = donor_wdi['year'] + 2

        cols = [
            c for c in donor_wdi.columns
            if c not in ['country', 'country_code', 'year']
        ]

        donor_wdi = donor_wdi[
            [c_col, 'year'] + cols
        ].rename(
            columns={c: f'{c}_lag2' for c in cols}
        )

        m = m.merge(
            donor_wdi,
            left_on=['country', 'year'],
            right_on=[c_col, 'year'],
            how='left'
        )

        total_grid = len(m)
        boundary_rows = int(m['year'].isin([2009, 2010]).sum())

        inactive_hs_rows = int(
            (
                (m['year'] >= 2011) &
                m['product_entry'].isna() &
                (m['product_code'] == '8803')
            ).sum()
        )

        valid_transitions = (
            m['capability_lag2'].notna() &
            m['capability'].notna()
        )

        n_trans = int(valid_transitions.sum())

        n_incumbents = int(
            (m[valid_transitions]['capability_lag2'] == 1.0).sum()
        )

        at_risk = m[
            valid_transitions &
            (m['capability_lag2'] == 0.0)
        ].copy()

        n_at_risk = len(at_risk)
        events_at_risk = int(
            (at_risk['product_entry'] == 1.0).sum()
        )

        complete = at_risk.dropna(
            subset=[
                'product_entry',
                'density_lag2',
                'rd_expenditure_lag2',
                'gdp_current_usd_lag2',
                'trade_openness_lag2'
            ]
        ).copy()

        complete = complete[
            complete['gdp_current_usd_lag2'] > 0
        ].copy()

        n_complete = len(complete)
        events_complete = int(
            (complete['product_entry'] == 1.0).sum()
        )

        entry_rate = events_complete / n_complete * 100
        d_sample = complete['density_lag2'].values

        if spec_type in ['Dual', 'Baseline / Dual']:
            panel_file = PANELS_DIR / f'layer_b_dual_rca_{th_out:.1f}.csv'
            complete.to_csv(panel_file, index=False)

        sample_flow_records.append({
            'Specification': spec_label,
            'Type': spec_type,
            'Outcome_RCA_Threshold': th_out,
            'Density_RCA_Threshold': th_dens,
            'Total_Structural_Grid': total_grid,
            'Boundary_Rows_Lag2': boundary_rows,
            'Inactive_HS_Rows': inactive_hs_rows,
            'Observed_Transitions': n_trans,
            'Incumbents_Excluded': n_incumbents,
            'At_Risk_Population': n_at_risk,
            'At_Risk_Events': events_at_risk,
            'Complete_Case_N': n_complete,
            'Complete_Case_Events': events_complete,
            'Entry_Rate_Pct': round(entry_rate, 3)
        })

        complete['log_gdp'] = np.log(
            complete['gdp_current_usd_lag2']
        )
        complete['rd'] = complete['rd_expenditure_lag2']
        complete['density'] = complete['density_lag2']
        complete['openness'] = complete['trade_openness_lag2']
        complete['inter'] = complete['density'] * complete['rd']

        y = complete['product_entry'].values

        X = sm.add_constant(
            complete[['density', 'rd', 'inter', 'log_gdp', 'openness']]
        )

        clusters = complete['country'].values

        m2 = sm.GLM(
            y, X, family=sm.families.Binomial()
        ).fit(
            cov_type='cluster',
            cov_kwds={'groups': clusters}
        )

        ame_df, contrast = compute_ame_and_contrast(m2, complete)

        ame_df['specification'] = spec_label
        ame_df['spec_type'] = spec_type
        ame_grid_records.append(ame_df)

        z_crit = stats.norm.ppf(0.975)

        b_inter = m2.params['inter']
        se_inter = m2.bse['inter']
        p_inter = m2.pvalues['inter']

        regression_records.append({
            'Specification': spec_label,
            'Type': spec_type,
            'Outcome_RCA_Threshold': th_out,
            'Density_RCA_Threshold': th_dens,
            'Complete_N': n_complete,
            'Entry_Events': events_complete,
            'Entry_Rate_Pct': round(entry_rate, 3),
            'Sample_Mean_Density': round(float(np.mean(d_sample)), 4),
            'Sample_Median_Density': round(float(np.median(d_sample)), 4),
            'Sample_Min_Density': round(float(np.min(d_sample)), 4),
            'Sample_Max_Density': round(float(np.max(d_sample)), 4),
            'Intercept': round(m2.params['const'], 4),
            'Intercept_SE': round(m2.bse['const'], 4),
            'Density_Coef': round(m2.params['density'], 4),
            'Density_SE': round(m2.bse['density'], 4),
            'Density_p': round(m2.pvalues['density'], 4),
            'RD_Coef': round(m2.params['rd'], 4),
            'RD_SE': round(m2.bse['rd'], 4),
            'RD_p': round(m2.pvalues['rd'], 4),
            'Inter_Coef': round(b_inter, 4),
            'Inter_SE': round(se_inter, 4),
            'Inter_CI_Lower': round(b_inter - z_crit * se_inter, 4),
            'Inter_CI_Upper': round(b_inter + z_crit * se_inter, 4),
            'Inter_p': round(p_inter, 4),
            'Log_GDP_Coef': round(m2.params['log_gdp'], 4),
            'Log_GDP_SE': round(m2.bse['log_gdp'], 4),
            'Log_GDP_p': round(m2.pvalues['log_gdp'], 4),
            'Openness_Coef': round(m2.params['openness'], 4),
            'Openness_SE': round(m2.bse['openness'], 4),
            'Openness_p': round(m2.pvalues['openness'], 4),
            'AME_Density_010': round(
                float(ame_df[ame_df['density'] == 0.1]['ame_rd'].iloc[0]), 4
            ),
            'AME_Density_010_SE': round(
                float(ame_df[ame_df['density'] == 0.1]['se'].iloc[0]), 4
            ),
            'AME_Density_050': round(
                float(ame_df[ame_df['density'] == 0.5]['ame_rd'].iloc[0]), 4
            ),
            'AME_Density_050_SE': round(
                float(ame_df[ame_df['density'] == 0.5]['se'].iloc[0]), 4
            ),
            'Contrast_050_minus_010': round(
                contrast['contrast_ame_050_minus_010'], 4
            ),
            'Contrast_SE': round(contrast['contrast_se'], 4),
            'Contrast_p': round(contrast['contrast_p'], 4)
        })

    df_flow = pd.DataFrame(sample_flow_records)
    df_flow.to_csv(
        RESULTS_W6 / 'capability_sensitivity_sample_flow.csv',
        index=False
    )

    print(
        '\nSaved sample flow table to results/week6/capability_sensitivity_sample_flow.csv'
    )

    df_reg = pd.DataFrame(regression_records)
    df_reg.to_csv(
        RESULTS_W6 / 'capability_measure_sensitivity_comparison.csv',
        index=False
    )

    print(
        'Saved regression comparison to results/week6/capability_measure_sensitivity_comparison.csv'
    )

    df_ame = pd.concat(ame_grid_records, ignore_index=True)
    df_ame.to_csv(
        RESULTS_W6 / 'capability_measure_ame_grid.csv',
        index=False
    )

    print('Saved AME grid table to results/week6/capability_measure_ame_grid.csv')

    dual_only = df_reg[
        df_reg['Type'].isin(['Dual', 'Baseline / Dual'])
    ].copy()

    dual_only.to_csv(
        RESULTS_W6 / 'capability_measure_dual_summary.csv',
        index=False
    )

    print('Saved dual summary table to results/week6/capability_measure_dual_summary.csv')
    print('\n=== All Sensitivity Calculations Completed Successfully ===')


if __name__ == '__main__':
    main()