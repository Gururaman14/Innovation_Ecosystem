from typing import Dict, Any, Optional
import argparse
import json
import numpy as np
import pandas as pd

from src.storage.interface import DataRepository
from src.storage.filesystem import FileSystemDataRepository


class HighTechSitingAdvisor:

    def __init__(self, repository: Optional[DataRepository] = None):
        self.repo = (
            repository
            if repository is not None
            else FileSystemDataRepository()
        )
        self._load_datasets()

    def _load_datasets(self):
        self.df_sectors = self.repo.get_sector_distribution()
        self.sector_map = dict(zip(
            self.df_sectors['sector'],
            self.df_sectors['Entry_Rate_Pct']
        ))

        self.df_dtw = self.repo.get_dtw_assignments()
        self.country_clusters = dict(zip(
            self.df_dtw['Country'],
            self.df_dtw['Cluster_ID']
        ))
        self.cluster_archetypes = dict(zip(
            self.df_dtw['Country'],
            self.df_dtw['Cluster_Archetype']
        ))

        try:
            self.df_prod = self.repo.get_product_mapping()
            desc_col = (
                'hs4_description'
                if 'hs4_description' in self.df_prod.columns
                else 'product_name'
            )

            self.prod_names = dict(zip(
                self.df_prod['hs4_code'].astype(str),
                self.df_prod[desc_col]
            ))
            self.prod_sectors = dict(zip(
                self.df_prod['hs4_code'].astype(str),
                self.df_prod['sector']
            ))
        except FileNotFoundError:
            self.df_prod = None
            self.prod_names = {}
            self.prod_sectors = {}

        df_2024 = self.repo.get_gravity_panel(year=2024)

        self.country_macro = df_2024.groupby('country').agg({
            'rd_expenditure_lag2': 'mean',
            'gdp_current_usd_lag2': 'mean',
            'trade_openness_lag2': 'mean'
        }).to_dict(orient='index')

        self.density_lookup = {}

        for _, row in df_2024.iterrows():
            c = str(row['country'])
            p = str(row['product_code'])
            self.density_lookup[(c, p)] = float(
                row.get('lagged_density', 0.20)
            )

    def evaluate_entry_opportunity(
        self,
        country: str,
        product_code: str,
        risk_appetite: str = "balanced"
    ) -> Dict[str, Any]:

        c_code = country.upper()
        p_code = str(product_code)

        if c_code not in self.country_macro:
            raise ValueError(
                f"Country {c_code} not recognized in reference panel "
                f"(Available: {list(self.country_macro.keys())})"
            )

        p_name = self.prod_names.get(
            p_code, f"HS Code {p_code}"
        )
        sector = self.prod_sectors.get(
            p_code, "Advanced Technology"
        )
        sector_baseline_rate = float(
            self.sector_map.get(sector, 4.003)
        )

        macro = self.country_macro[c_code]
        rd_intensity = float(macro['rd_expenditure_lag2'])
        log_gdp = float(np.log(macro['gdp_current_usd_lag2']))
        openness = float(macro['trade_openness_lag2'])

        density = self.density_lookup.get(
            (c_code, p_code), 0.22
        )

        cluster_id = self.country_clusters.get(c_code, 2)
        archetype = self.cluster_archetypes.get(
            c_code, "Industrial Innovator"
        )

        b0 = 2.9062
        b_dens = 1.8779
        b_rd = 0.2821
        b_inter = 0.7704
        b_gdp = -0.2906
        b_open = 0.0039

        eta = (
            b0
            + b_dens * density
            + b_rd * rd_intensity
            + b_inter * (density * rd_intensity)
            + b_gdp * log_gdp
            + b_open * openness
        )

        prob = 1.0 / (1.0 + np.exp(-eta))

        base_reversion = 33.11

        if cluster_id == 1:
            reversion_hazard = base_reversion + 8.5
        elif cluster_id == 3:
            reversion_hazard = base_reversion + 5.0
        else:
            reversion_hazard = max(
                15.0, base_reversion - 7.0
            )

        if density > 0.30:
            reversion_hazard -= 6.0
        elif density < 0.10:
            reversion_hazard += 12.0

        reversion_hazard = float(
            np.clip(reversion_hazard, 10.0, 65.0)
        )

        threshold_map = {
            "conservative": 0.08,
            "balanced": 0.0493,
            "aggressive": 0.030
        }

        tau_star = threshold_map.get(
            risk_appetite.lower(), 0.0493
        )

        if density >= 0.25 and prob >= tau_star:
            tier = "TIER 1: HIGH-CONVICTION EXPANSION (GREEN)"
            recommendation = (
                "Strong local adjacent capabilities. Low technological distance. "
                "Deploy direct CAPEX and scale operations. R&D investments will effectively compound efficiency."
            )
            action_code = "PROCEED_SCALE"

        elif density >= 0.15:
            tier = "TIER 2: CONDITIONAL EXPANSION (AMBER)"
            recommendation = (
                "Moderate ecosystem relatedness. Do not enter as an isolated entity. "
                "Co-invest in local tier-2/tier-3 suppliers or form joint ventures to mitigate the 33% reversion hazard."
            )
            action_code = "CO_INVEST_SUPPLIERS"

        else:
            tier = "TIER 3: CAPITAL TRAP / DISTAL LAUNCH (RED)"
            recommendation = (
                f"Severe technological distance (Density = {density:.3f} < 0.15). "
                "Empirical data demonstrates R&D expenditure cannot compensate for missing adjacent supply chains. "
                "High probability of post-entry collapse within 12 months. Recommend alternative site."
            )
            action_code = "ABORT_REVISE_SITE"

        return {
            "country": c_code,
            "product_code": p_code,
            "product_name": p_name,
            "sector": sector,
            "sector_entry_mobility_pct": sector_baseline_rate,
            "cluster_archetype": archetype,
            "capability_density": round(density, 4),
            "national_rd_intensity_pct": round(rd_intensity, 2),
            "calibrated_entry_probability": round(prob, 4),
            "decision_threshold_applied": tau_star,
            "one_year_reversion_hazard_pct": round(
                reversion_hazard, 2
            ),
            "strategic_tier": tier,
            "action_code": action_code,
            "actionable_recommendation": recommendation,
            "shap_driver_ranking": [
                {
                    "factor": "Trade Openness",
                    "direction": "Positive",
                    "weight": "High (0.334)"
                },
                {
                    "factor": "Capability Density",
                    "direction": "Positive",
                    "weight": "High (0.276)"
                },
                {
                    "factor": "National R&D Intensity",
                    "direction": "Context-Dependent",
                    "weight": "Moderate (0.262)"
                },
                {
                    "factor": "Interaction (Density x R&D)",
                    "direction": "Non-Compensatory",
                    "weight": "Moderate (0.253)"
                }
            ]
        }


def format_executive_report(eval_result: Dict[str, Any]) -> str:
    res = eval_result
    sep = "=" * 80
    subsep = "-" * 80

    lines = [
        sep,
        "  HIGH-TECH ENTERPRISE EXPANSION & SITE SELECTION BRIEFING",
        f"  Target: {res['country']} | Product: {res['product_code']} - {res['product_name']}",
        sep,
        f"  Strategic Assessment:    {res['strategic_tier']}",
        f"  Action Decision:         {res['action_code']}",
        subsep,
        "  Ecosystem Diagnostic:",
        f"    * Developmental Archetype:    {res['cluster_archetype']}",
        f"    * Capability Density (Omega): {res['capability_density']:.4f} (Benchmark: >= 0.20 required for viable scale)",
        f"    * Sector Entry Mobility:      {res['sector_entry_mobility_pct']:.2f}% ({res['sector']})",
        f"    * National R&D Intensity:     {res['national_rd_intensity_pct']:.2f}% of GDP",
        subsep,
        "  Risk & Failure Probabilities:",
        f"    * Calibrated Entry Odds:      {res['calibrated_entry_probability'] * 100:.2f}% (Threshold: >= {res['decision_threshold_applied'] * 100:.2f}%)",
        f"    * 1-Year Reversion Hazard:    {res['one_year_reversion_hazard_pct']:.2f}% (Historical baseline: 33.11%)",
        subsep,
        "  Strategic Playbook Recommendation:",
        f"    {res['actionable_recommendation']}",
        sep
    ]

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="High-Tech Enterprise Siting & Expansion Risk Advisor"
    )

    parser.add_argument(
        "--country", type=str, default="MYS",
        help="ISO3 Country code (e.g. MYS, IRL, DEU, USA)"
    )
    parser.add_argument(
        "--product", type=str, default="8542",
        help="HS-4 Product code (e.g. 8542 for Integrated Circuits)"
    )
    parser.add_argument(
        "--risk-appetite", type=str, default="balanced",
        choices=["conservative", "balanced", "aggressive"]
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output in machine-readable JSON format"
    )

    args = parser.parse_args()

    advisor = HighTechSitingAdvisor()
    result = advisor.evaluate_entry_opportunity(
        args.country,
        args.product,
        args.risk_appetite
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_executive_report(result))


if __name__ == "__main__":
    main()