from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import DECISION_DIR
from src.storage.filesystem import FileSystemDataRepository
from src.storage.interface import DataRepository


def _parse_finite_threshold(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None

def _extract_b7_threshold_options(frozen_artifact: Any) -> Dict[str, float]:
    options: Dict[str, float] = {"Baseline Entry Rate (4.93%)": 0.0493}
    selected = frozen_artifact.get("selected_thresholds") if isinstance(frozen_artifact, dict) else None
    if not isinstance(selected, dict):
        return options

    b7 = next(
        (
            candidate
            for key in ("Model_B7_XGBoost", "Model B7 (XGBoost)")
            for candidate in (selected.get(key),)
            if isinstance(candidate, dict) and candidate
        ),
        None,
    )
    if not b7:
        return options

    criteria = (
        ("Frozen B7 F1", ("frozen_threshold_f1", "opt_f1_threshold")),
        ("Frozen B7 F2", ("frozen_threshold_f2", "opt_f2_threshold")),
    )
    for label_prefix, candidate_keys in criteria:
        val = next(
            (
                parsed
                for k in candidate_keys
                for parsed in (_parse_finite_threshold(b7.get(k)),)
                if parsed is not None
            ),
            None,
        )
        if val is not None:
            options[f"{label_prefix} ({val * 100:.2f}%)"] = val
    return options


class CounterfactualPolicySimulator:
    def __init__(self, repository: Optional[DataRepository] = None, research_repository: Optional[Any] = None, year: int = 2024):
        self.repo = repository if repository is not None else FileSystemDataRepository()
        self.research_repo = research_repository
        self.year = int(year)
        self._load_baseline_data()

    def _uses_research_repository(self) -> bool:
        return self.research_repo is not None or hasattr(type(self.repo), "get_layer_a_gravity_panel")

    def _active_research_repo(self) -> Any:
        return self.research_repo if self.research_repo is not None else self.repo

    def _load_baseline_data(self):
        use_research = self._uses_research_repository()
        res_repo = self._active_research_repo()

        if use_research and hasattr(type(res_repo), "get_layer_a_gravity_panel"):
            cols = [
                "country",
                "year",
                "product_code",
                "export_value_usd",
                "lagged_density",
                "density_lag2",
                "rd_expenditure_lag2",
                "trade_openness_lag2",
                "gdp_current_usd_lag2",
            ]
            df_grav = res_repo.get_layer_a_gravity_panel(columns=cols)
            try:
                df_prod = res_repo.get_product_reference()
                desc_col = "hs4_description" if "hs4_description" in df_prod.columns else "product_name"
                code_col = "hs4_code" if "hs4_code" in df_prod.columns else "product_code"
                sec_col = "sector" if "sector" in df_prod.columns else "category"
                self.prod_names = dict(zip(df_prod[code_col].astype(str), df_prod[desc_col]))
                self.prod_sectors = dict(zip(df_prod[code_col].astype(str), df_prod[sec_col]))
            except (FileNotFoundError, ValueError):
                self.prod_names = {}
                self.prod_sectors = {}
        else:
            df_grav = self.repo.get_gravity_panel()
            try:
                df_prod = self.repo.get_product_mapping()
                desc_col = "hs4_description" if "hs4_description" in df_prod.columns else "product_name"
                self.prod_names = dict(zip(df_prod["hs4_code"].astype(str), df_prod[desc_col]))
                self.prod_sectors = dict(zip(df_prod["hs4_code"].astype(str), df_prod["sector"]))
            except FileNotFoundError:
                self.prod_names = {}
                self.prod_sectors = {}

        df_grav = df_grav.copy()
        df_grav["rd_expenditure_lag2"] = df_grav.groupby("country")["rd_expenditure_lag2"].ffill()
        df_grav["trade_openness_lag2"] = df_grav.groupby("country")["trade_openness_lag2"].ffill()
        df_grav["gdp_current_usd_lag2"] = df_grav.groupby("country")["gdp_current_usd_lag2"].ffill()
        self.df_2024 = df_grav[df_grav["year"] == self.year].copy()

    def get_available_countries(self) -> List[str]:
        if hasattr(self, "df_2024") and "country" in self.df_2024.columns:
            return sorted(self.df_2024["country"].dropna().unique().tolist())
        return []

    def get_available_sectors(self) -> List[str]:
        if hasattr(self, "df_2024") and not self.df_2024.empty:
            codes = set(self.df_2024["product_code"].astype(str).unique().tolist())
            return sorted({str(self.prod_sectors[c]) for c in codes if c in self.prod_sectors and pd.notna(self.prod_sectors[c])})
        return sorted({str(s) for s in self.prod_sectors.values() if pd.notna(s)})

    def get_policy_context_summary(self, analytics_bundle: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        tables = (analytics_bundle or {}).get("tables", {})
        layer_b_summary = (analytics_bundle or {}).get("layer_b_summary", {})
        frozen_artifact = (analytics_bundle or {}).get("frozen_threshold_artifact", {})

        ppml_df = tables.get("ppml_estimation_results")
        if ppml_df is None and self._uses_research_repository() and hasattr(type(self._active_research_repo()), "get_analytics_table"):
            try:
                ppml_df = self._active_research_repo().get_analytics_table("ppml_estimation_results")
            except (FileNotFoundError, ValueError):
                ppml_df = None

        eval_df = tables.get("threshold_optimization_results")
        ml_df = tables.get("ml_model_metrics")

        if not frozen_artifact and self._uses_research_repository() and hasattr(type(self._active_research_repo()), "get_frozen_threshold_artifact"):
            try:
                frozen_artifact = self._active_research_repo().get_frozen_threshold_artifact()
            except (FileNotFoundError, ValueError):
                frozen_artifact = {}
        if not frozen_artifact and hasattr(type(self.repo), "get_frozen_thresholds"):
            try:
                frozen_artifact = self.repo.get_frozen_thresholds()
            except (FileNotFoundError, ValueError):
                frozen_artifact = {}

        thresholds = _extract_b7_threshold_options(frozen_artifact)

        ppml_spec3 = {}
        if isinstance(ppml_df, pd.DataFrame) and not ppml_df.empty:
            spec3 = ppml_df[ppml_df["model_id"].astype(str) == "PPML_SPEC_3_PRODUCT_YEAR"]
            if not spec3.empty:
                r = spec3.iloc[0]
                ppml_spec3 = {
                    "density_coef": float(r["density_coef"]),
                    "rd_coef": float(r["rd_coef"]),
                    "inter_coef": float(r["inter_coef"]),
                    "inter_p": float(r["inter_p"]),
                }

        return {
            "layer_b_n_obs": layer_b_summary.get("n_obs"),
            "layer_b_n_events": layer_b_summary.get("n_events"),
            "layer_b_entry_rate_pct": layer_b_summary.get("entry_rate_pct"),
            "ppml_spec3": ppml_spec3,
            "ml_models_count": int(ml_df["model_name"].nunique()) if isinstance(ml_df, pd.DataFrame) and not ml_df.empty else 0,
            "threshold_rows_count": int(len(eval_df)) if isinstance(eval_df, pd.DataFrame) else 0,
            "threshold_options": thresholds,
            "frozen_sha256_present": bool(isinstance(frozen_artifact, dict) and frozen_artifact.get("artifact_metadata")),
        }

    def simulate_rd_shock(self, country: str, delta_rd_pct_gdp: float = 0.50, strategy: str = "smart_specialization", operating_threshold: float = 0.0493, sector_filter: Optional[str] = None) -> Dict[str, Any]:
        c_code = country.upper()
        sub = self.df_2024[self.df_2024["country"] == c_code].copy()
        if sector_filter and sector_filter != "All Sectors":
            sub = sub[sub["product_code"].astype(str).map(lambda p: self.prod_sectors.get(p) == sector_filter)].copy()

        if len(sub) == 0:
            raise ValueError(f"Country {c_code} not found in {self.year} panel.")

        base_rd_val = sub["rd_expenditure_lag2"].iloc[0]
        if pd.isna(base_rd_val):
            valid_rds = self.df_2024.loc[self.df_2024["country"] == c_code, "rd_expenditure_lag2"].dropna()
            base_rd = float(valid_rds.iloc[-1]) if not valid_rds.empty else 0.65
        else:
            base_rd = float(base_rd_val)

        raw_gdp = sub["gdp_current_usd_lag2"].iloc[0]
        raw_open = sub["trade_openness_lag2"].iloc[0]
        if pd.isna(raw_gdp) or float(raw_gdp) <= 0 or pd.isna(raw_open):
            raise ValueError(f"Incomplete macro inputs for {c_code} in {self.year}; missing values cannot be imputed as 0.")

        gdp_val = float(raw_gdp)
        log_gdp = float(np.log(gdp_val))
        openness = float(raw_open)

        b0 = 2.9062
        b_dens = 1.8779
        b_rd = 0.2821
        b_inter = 0.7704
        b_gdp = -0.2906
        b_open = 0.0039

        ppml_beta_rd = 0.3618
        ppml_beta_inter = -1.6829

        results = []
        for _, row in sub.iterrows():
            p_code = str(row["product_code"])
            raw_dens = row["lagged_density"] if "lagged_density" in row.index and pd.notna(row["lagged_density"]) else row.get("density_lag2", 0.20)
            if pd.isna(raw_dens):
                continue
            density = float(raw_dens)
            raw_exp = row.get("export_value_usd", 0.0)
            export_val = float(raw_exp) if pd.notna(raw_exp) else 0.0

            if strategy == "smart_specialization" and density < 0.20:
                applied_delta_rd = 0.0
            elif strategy == "distal_leap" and density >= 0.20:
                applied_delta_rd = 0.0
            else:
                applied_delta_rd = delta_rd_pct_gdp

            counter_rd = base_rd + applied_delta_rd

            eta_base = b0 + b_dens * density + b_rd * base_rd + b_inter * (density * base_rd) + b_gdp * log_gdp + b_open * openness
            p_base = 1.0 / (1.0 + np.exp(-eta_base))

            eta_counter = b0 + b_dens * density + b_rd * counter_rd + b_inter * (density * counter_rd) + b_gdp * log_gdp + b_open * openness
            p_counter = 1.0 / (1.0 + np.exp(-eta_counter))

            new_entry = bool((p_base < operating_threshold) and (p_counter >= operating_threshold))

            base_reversion = 33.11
            reversion_hazard = base_reversion - (6.0 if density > 0.30 else (-12.0 if density < 0.10 else 0.0))
            persistence_prob = float(np.clip(1.0 - (reversion_hazard / 100.0), 0.30, 0.90))

            if applied_delta_rd > 0:
                pct_export_gain = np.exp(ppml_beta_rd * applied_delta_rd + ppml_beta_inter * (density * applied_delta_rd)) - 1.0
                expected_gain_usd = export_val * pct_export_gain
            else:
                expected_gain_usd = 0.0

            results.append({
                "product_code": p_code,
                "product_name": self.prod_names.get(p_code, f"HS {p_code}"),
                "sector": self.prod_sectors.get(p_code, "Technology"),
                "capability_density": round(density, 4),
                "baseline_prob": round(float(p_base), 4),
                "counterfactual_prob": round(float(p_counter), 4),
                "new_entry_induced": new_entry,
                "persistence_probability": round(persistence_prob, 3),
                "baseline_export_usd": round(export_val, 2),
                "expected_export_gain_usd": round(float(expected_gain_usd), 2),
            })

        df_sim = pd.DataFrame(results)
        if df_sim.empty:
            raise ValueError(f"No valid products matched filters for {c_code} in {self.year}.")

        total_new_entries = int(df_sim["new_entry_induced"].sum())
        expected_persistent_entries = float((df_sim["new_entry_induced"] * df_sim["persistence_probability"]).sum())
        total_export_gain_m_usd = float(df_sim["expected_export_gain_usd"].sum() / 1e6)
        cost_of_rd_m_usd = float((delta_rd_pct_gdp / 100.0) * gdp_val / 1e6)
        roi_ratio = float(total_export_gain_m_usd / cost_of_rd_m_usd) if cost_of_rd_m_usd > 0 else 0.0

        return {
            "country": c_code,
            "strategy": strategy,
            "delta_rd_pct_gdp": delta_rd_pct_gdp,
            "baseline_rd_pct_gdp": base_rd,
            "counterfactual_rd_pct_gdp": round(base_rd + delta_rd_pct_gdp, 2),
            "simulated_products_count": len(df_sim),
            "total_new_entries_induced": total_new_entries,
            "expected_persistent_entries": round(expected_persistent_entries, 2),
            "total_export_gain_m_usd": round(total_export_gain_m_usd, 2),
            "cost_of_rd_subsidy_m_usd": round(cost_of_rd_m_usd, 2),
            "portfolio_roi_ratio": round(roi_ratio, 4),
            "operating_threshold": operating_threshold,
            "details_dataframe": df_sim,
        }

def run_multi_strategy_comparison(country: str = "MYS", delta_rd: float = 0.50, repository: Optional[DataRepository] = None, research_repository: Optional[Any] = None, operating_threshold: float = 0.0493, sector_filter: Optional[str] = None, write_output: bool = True) -> pd.DataFrame:
    simulator = CounterfactualPolicySimulator(repository=repository, research_repository=research_repository)
    strategies = ["smart_specialization", "broad_brush", "distal_leap"]
    records = []
    for strat in strategies:
        res = simulator.simulate_rd_shock(
            country,
            delta_rd_pct_gdp=delta_rd,
            strategy=strat,
            operating_threshold=operating_threshold,
            sector_filter=sector_filter,
        )
        records.append({
            "Country": res["country"],
            "Strategy": strat.replace("_", " ").title(),
            "R&D_Shock_Pct_GDP": f"+{delta_rd:.2f}%",
            "New_Product_Entries": res["total_new_entries_induced"],
            "Persistent_Entries": res["expected_persistent_entries"],
            "Export_Gain_Million_USD": res["total_export_gain_m_usd"],
            "Estimated_Subsidy_Cost_Million_USD": res["cost_of_rd_subsidy_m_usd"],
            "Portfolio_Efficiency_Ratio": res["portfolio_roi_ratio"],
        })
    df_comp = pd.DataFrame(records)
    if write_output:
        df_comp.to_csv(DECISION_DIR / f"counterfactual_comparison_{country.lower()}.csv", index=False)
    return df_comp
