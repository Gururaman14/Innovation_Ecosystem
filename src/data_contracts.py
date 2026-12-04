import numpy as np
import pandas as pd
from config import LAYER_A_PANEL, LAYER_B_PANEL


class DataContractViolation(Exception):
    pass

def _load_layer_a_for_contracts(filepath=LAYER_A_PANEL, repository=None):
    if filepath != LAYER_A_PANEL or repository is None:
        if not filepath.exists():
            raise FileNotFoundError(f"Layer A panel not found: {filepath}")
        return pd.read_csv(filepath, dtype={'product_code': str})
    if hasattr(type(repository), "get_layer_a_gravity_panel"):
        return repository.get_layer_a_gravity_panel()
    return repository.get_gravity_panel()

def validate_layer_a_contracts(filepath=LAYER_A_PANEL, repository=None):
    df = _load_layer_a_for_contracts(filepath=filepath, repository=repository)

    required_cols = ['country', 'product_code', 'year', 'export_value_usd', 'lagged_density', 'rd_expenditure_lag2', 'gdp_current_usd_lag2', 'trade_openness_lag2']
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise DataContractViolation(f"Layer A missing columns: {missing_cols}")

    sub = df[df['year'] >= 2011].dropna(subset=['export_value_usd', 'lagged_density', 'rd_expenditure_lag2', 'gdp_current_usd_lag2', 'trade_openness_lag2']).copy()
    sub = sub[sub['gdp_current_usd_lag2'] > 0].copy()

    total_rows = len(sub)
    zero_rows = int((sub['export_value_usd'] == 0).sum())

    hs8803_total = int(((df['product_code'].astype(str) == '8803') & (df['year'] >= 2022)).sum())
    hs8803_complete = int(((sub['product_code'].astype(str) == '8803') & (sub['year'] >= 2022)).sum())

    pairs = sub.groupby(['country', 'product_code'])['export_value_usd'].sum()
    zero_pairs = int((pairs == 0).sum())

    checks = {
        "total_estimation_rows": (total_rows, 79704),
        "zero_export_rows": (zero_rows, 3797),
        "hs8803_total_post2021": (hs8803_total, 54),
        "hs8803_sub_post2021": (hs8803_complete, 51),
        "all_zero_separated_dyads": (zero_pairs, 85)
    }

    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise DataContractViolation(f"Layer A {name}: expected {expected}, found {actual}")

    return {
        "status": "PASS",
        "total_estimation_rows": total_rows,
        "zero_export_rows": zero_rows,
        "zero_pct": float(zero_rows / total_rows * 100),
        "hs8803_total_post2021": hs8803_total,
        "hs8803_sub_post2021": hs8803_complete,
        "total_dyads": len(pairs),
        "all_zero_separated_dyads": zero_pairs,
        "effective_estimation_sample_dyad_fe": total_rows - 1166
    }

def _load_layer_b_for_contracts(filepath=LAYER_B_PANEL, repository=None):
    if filepath != LAYER_B_PANEL or repository is None:
        if not filepath.exists():
            raise FileNotFoundError(f"Layer B panel not found: {filepath}")
        return pd.read_csv(filepath, dtype={'product_code': str})
    if hasattr(type(repository), "get_layer_b_at_risk_complete"):
        return repository.get_layer_b_at_risk_complete()
    return repository.get_layer_b_target_panel()

def validate_layer_b_contracts(filepath=LAYER_B_PANEL, repository=None):
    df = _load_layer_b_for_contracts(filepath=filepath, repository=repository)

    required_cols = ['country', 'product_code', 'year', 'product_entry', 'lagged_density', 'rd_expenditure_lag2', 'gdp_current_usd_lag2', 'trade_openness_lag2']
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise DataContractViolation(f"Layer B missing columns: {missing_cols}")

    if 'capability_lag2' in df.columns:
        incumbents = int((df['capability_lag2'] != 0.0).sum())
        if incumbents > 0:
            raise DataContractViolation(f"Layer B contains {incumbents} incumbent rows")

    total_rows = len(df)
    entry_events = int(df['product_entry'].sum())
    entry_rate = entry_events / total_rows * 100
    country_count = df['country'].nunique()

    checks = {
        "complete_case_sample": (total_rows, 4147),
        "entry_events": (entry_events, 166),
        "unique_countries": (country_count, 18)
    }

    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise DataContractViolation(f"Layer B {name}: expected {expected}, found {actual}")

    if not np.isclose(entry_rate, 4.00289, atol=1e-3):
        raise DataContractViolation(f"Layer B entry rate: {entry_rate:.4f}%")

    return {
        "status": "PASS",
        "complete_case_sample": total_rows,
        "entry_events": entry_events,
        "entry_rate_pct": float(entry_rate),
        "unique_countries": country_count,
        "mean_density": float(df['lagged_density'].mean()),
        "std_density": float(df['lagged_density'].std()),
        "mean_rd": float(df['rd_expenditure_lag2'].mean()),
        "std_rd": float(df['rd_expenditure_lag2'].std())
    }

def run_full_data_audit(repository=None):
    return (validate_layer_a_contracts(repository=repository), validate_layer_b_contracts(repository=repository))
