"""
Counterfactual Innovation Policy & R&D Simulation Engine.
Simulates macro-level R&D policy interventions and evaluates structural portfolio returns,
comparing broad-brush R&D subsidies against Smart Specialization and Distal Leap strategies.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from config import DECISION_DIR
from src.storage.interface import DataRepository
from src.storage.filesystem import FileSystemDataRepository


class CounterfactualPolicySimulator:
    """
    Simulates counterfactual R&D shocks on national product portfolios,
    evaluating new product entries, persistence hazards, and continuous export returns.
    """

    def __init__(self, repository: Optional[DataRepository] = None):
        self.repo = (
            repository
            if repository is not None
            else FileSystemDataRepository()
        )
        self._load_baseline_data()

    def _load_baseline_data(self):
        df_grav = self.repo.get_gravity_panel()
        # Forward-fill macro features within each country to resolve trailing indicator lags
        df_grav['rd_expenditure_lag2'] = df_grav.groupby('country')['rd_expenditure_lag2'].ffill()
        df_grav['trade_openness_lag2'] = df_grav.groupby('country')['trade_openness_lag2'].ffill()
        df_grav['gdp_current_usd_lag2'] = df_grav.groupby('country')['gdp_current_usd_lag2'].ffill()
        self.df_2024 = df_grav[df_grav['year'] == 2024].copy()

        # Product mappings
        try:
            df_prod = self.repo.get_product_mapping()
            desc_col = (
                'hs4_description'
                if 'hs4_description' in df_prod.columns
                else 'product_name'
            )
            self.prod_names = dict(zip(
                df_prod['hs4_code'].astype(str),
                df_prod[desc_col]
            ))
            self.prod_sectors = dict(zip(
                df_prod['hs4_code'].astype(str),
                df_prod['sector']
            ))
        except FileNotFoundError:
            self.prod_names = {}
            self.prod_sectors = {}

    def get_available_countries(self) -> List[str]:
        """Returns a sorted list of unique country codes available in the 2024 baseline data."""
        if hasattr(self, 'df_2024') and 'country' in self.df_2024.columns:
            return sorted(self.df_2024['country'].dropna().unique().tolist())
        return []

    def simulate_rd_shock(
        self,
        country: str,
        delta_rd_pct_gdp: float = 0.50,
        strategy: str = "smart_specialization",
        operating_threshold: float = 0.0493
    ) -> Dict[str, Any]:

        """
        Simulates counterfactual R&D shock (e.g. +0.50% GDP) under three distinct strategic paradigms:
        1. 'smart_specialization': Focuses R&D on adjacent products (Omega >= 0.20)
        2. 'distal_leap': Allocates R&D to distant products (Omega < 0.15)
        3. 'broad_brush': Uniform national R&D increase across all candidate products
        """

        c_code = country.upper()
        sub = self.df_2024[self.df_2024['country'] == c_code].copy()

        if len(sub) == 0:
            raise ValueError(f"Country {c_code} not found in 2024 panel.")

        base_rd_val = sub['rd_expenditure_lag2'].iloc[0]
        if pd.isna(base_rd_val):
            valid_rds = self.df_2024.loc[self.df_2024['country'] == c_code, 'rd_expenditure_lag2'].dropna()
            base_rd = float(valid_rds.iloc[-1]) if not valid_rds.empty else 0.65
        else:
            base_rd = float(base_rd_val)

        gdp_val = float(sub['gdp_current_usd_lag2'].iloc[0])
        log_gdp = float(np.log(gdp_val))
        openness = float(sub['trade_openness_lag2'].iloc[0])

        # Model B2 Econometric Parameters
        b0 = 2.9062
        b_dens = 1.8779
        b_rd = 0.2821
        b_inter = 0.7704
        b_gdp = -0.2906
        b_open = 0.0039

        # Layer A PPML Parameters (Spec 3)
        ppml_beta_dens = 9.1951
        ppml_beta_rd = 0.3618
        ppml_beta_inter = -1.6829

        results = []

        for _, row in sub.iterrows():
            p_code = str(row['product_code'])
            density = float(row.get('lagged_density', 0.20))
            export_val = float(row.get('export_value_usd', 0.0))

            # Strategy Filter
            if strategy == "smart_specialization" and density < 0.20:
                applied_delta_rd = 0.0
            elif strategy == "distal_leap" and density >= 0.20:
                applied_delta_rd = 0.0
            else:
                applied_delta_rd = delta_rd_pct_gdp

            counter_rd = base_rd + applied_delta_rd

            # Baseline entry probability
            eta_base = (
                b0
                + b_dens * density
                + b_rd * base_rd
                + b_inter * (density * base_rd)
                + b_gdp * log_gdp
                + b_open * openness
            )
            p_base = 1.0 / (1.0 + np.exp(-eta_base))

            # Counterfactual entry probability
            eta_counter = (
                b0
                + b_dens * density
                + b_rd * counter_rd
                + b_inter * (density * counter_rd)
                + b_gdp * log_gdp
                + b_open * openness
            )
            p_counter = 1.0 / (1.0 + np.exp(-eta_counter))

            new_entry = bool(
                (p_base < operating_threshold)
                and (p_counter >= operating_threshold)
            )

            # Reversion hazard calculation
            base_reversion = 33.11
            reversion_hazard = base_reversion - (
                6.0 if density > 0.30
                else (-12.0 if density < 0.10 else 0.0)
            )
            persistence_prob = float(np.clip(
                1.0 - (reversion_hazard / 100.0),
                0.30,
                0.90
            ))

            # PPML Export growth elasticity
            if applied_delta_rd > 0:
                pct_export_gain = np.exp(
                    ppml_beta_rd * applied_delta_rd
                    + ppml_beta_inter * (density * applied_delta_rd)
                ) - 1.0
                expected_gain_usd = export_val * pct_export_gain
            else:
                expected_gain_usd = 0.0

            results.append({
                "product_code": p_code,
                "product_name": self.prod_names.get(
                    p_code, f"HS {p_code}"
                ),
                "sector": self.prod_sectors.get(
                    p_code, "Technology"
                ),
                "capability_density": round(density, 4),
                "baseline_prob": round(float(p_base), 4),
                "counterfactual_prob": round(float(p_counter), 4),
                "new_entry_induced": new_entry,
                "persistence_probability": round(persistence_prob, 3),
                "baseline_export_usd": round(export_val, 2),
                "expected_export_gain_usd": round(
                    float(expected_gain_usd), 2
                )
            })

        df_sim = pd.DataFrame(results)

        total_new_entries = int(
            df_sim['new_entry_induced'].sum()
        )
        expected_persistent_entries = float(
            (
                df_sim['new_entry_induced']
                * df_sim['persistence_probability']
            ).sum()
        )
        total_export_gain_m_usd = float(
            df_sim['expected_export_gain_usd'].sum() / 1e6
        )

        # Policy cost estimation: delta_rd % of GDP in USD
        cost_of_rd_m_usd = float(
            (delta_rd_pct_gdp / 100.0) * gdp_val / 1e6
        )
        roi_ratio = (
            float(total_export_gain_m_usd / cost_of_rd_m_usd)
            if cost_of_rd_m_usd > 0 else 0.0
        )

        return {
            "country": c_code,
            "strategy": strategy,
            "delta_rd_pct_gdp": delta_rd_pct_gdp,
            "baseline_rd_pct_gdp": base_rd,
            "counterfactual_rd_pct_gdp": round(
                base_rd + delta_rd_pct_gdp, 2
            ),
            "simulated_products_count": len(df_sim),
            "total_new_entries_induced": total_new_entries,
            "expected_persistent_entries": round(
                expected_persistent_entries, 2
            ),
            "total_export_gain_m_usd": round(
                total_export_gain_m_usd, 2
            ),
            "cost_of_rd_subsidy_m_usd": round(
                cost_of_rd_m_usd, 2
            ),
            "portfolio_roi_ratio": round(roi_ratio, 4),
            "details_dataframe": df_sim
        }


def run_multi_strategy_comparison(
    country: str = "MYS",
    delta_rd: float = 0.50,
    repository: Optional[DataRepository] = None
) -> pd.DataFrame:

    """Compares the three strategic paradigms side-by-side for a given country."""

    simulator = CounterfactualPolicySimulator(repository=repository)
    strategies = [
        "smart_specialization",
        "broad_brush",
        "distal_leap"
    ]

    records = []

    for strat in strategies:
        res = simulator.simulate_rd_shock(
            country,
            delta_rd_pct_gdp=delta_rd,
            strategy=strat
        )

        records.append({
            "Country": res["country"],
            "Strategy": strat.replace("_", " ").title(),
            "R&D_Shock_Pct_GDP": f"+{delta_rd:.2f}%",
            "New_Product_Entries": res["total_new_entries_induced"],
            "Persistent_Entries": res["expected_persistent_entries"],
            "Export_Gain_Million_USD": res["total_export_gain_m_usd"],
            "Estimated_Subsidy_Cost_Million_USD": res["cost_of_rd_subsidy_m_usd"],
            "Portfolio_Efficiency_Ratio": res["portfolio_roi_ratio"]
        })

    df_comp = pd.DataFrame(records)

    df_comp.to_csv(
        DECISION_DIR / f"counterfactual_comparison_{country.lower()}.csv",
        index=False
    )

    return df_comp