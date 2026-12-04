import argparse
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.storage.filesystem import FileSystemDataRepository
from src.storage.interface import DataRepository


def _is_finite_number(val: Any) -> bool:
    if val is None or pd.isna(val):
        return False
    return bool(np.isfinite(float(val)))

def _fmt_num(val: Any, suffix: str = "", scale: float = 1.0, decimals: int = 2) -> str:
    if not _is_finite_number(val):
        return "N/A"
    return f"{float(val) * scale:.{decimals}f}{suffix}"

class HighTechSitingAdvisor:
    def __init__(self, repository: Optional[DataRepository] = None, research_repository: Optional[Any] = None, year: int = 2024):
        self.repo = repository if repository is not None else FileSystemDataRepository()
        self.research_repo = research_repository
        self.year = int(year)
        self._load_datasets()

    def _uses_research_repository(self) -> bool:
        return self.research_repo is not None or hasattr(type(self.repo), "get_layer_a_gravity_panel")

    def _active_research_repo(self) -> Any:
        return self.research_repo if self.research_repo is not None else self.repo

    def _load_datasets(self):
        use_research = self._uses_research_repository()
        res_repo = self._active_research_repo()

        if use_research and hasattr(type(res_repo), "get_layer_a_gravity_panel"):
            if hasattr(self.repo, "get_sector_distribution"):
                try:
                    self.df_sectors = self.repo.get_sector_distribution()
                    self.sector_map = dict(zip(self.df_sectors["sector"], self.df_sectors["Entry_Rate_Pct"]))
                except FileNotFoundError:
                    self.df_sectors = pd.DataFrame()
                    self.sector_map = {}
            else:
                self.df_sectors = pd.DataFrame()
                self.sector_map = {}

            if not self.sector_map:
                try:
                    df_b_sec = res_repo.get_layer_b_target_panel(columns=["sector", "product_entry"])
                    sec_g = df_b_sec.groupby("sector")["product_entry"].mean() * 100.0
                    self.sector_map = {str(k): round(float(v), 3) for k, v in sec_g.items()}
                except (FileNotFoundError, ValueError):
                    self.sector_map = {}

            if hasattr(self.repo, "get_dtw_assignments"):
                try:
                    self.df_dtw = self.repo.get_dtw_assignments()
                    self.country_clusters = dict(zip(self.df_dtw["Country"], self.df_dtw["Cluster_ID"]))
                    self.cluster_archetypes = dict(zip(self.df_dtw["Country"], self.df_dtw["Cluster_Archetype"]))
                except FileNotFoundError:
                    self.df_dtw = pd.DataFrame()
                    self.country_clusters = {}
                    self.cluster_archetypes = {}
            else:
                self.df_dtw = pd.DataFrame()
                self.country_clusters = {}
                self.cluster_archetypes = {}

            if not self.country_clusters and hasattr(type(res_repo), "get_analytics_table"):
                try:
                    df_clusters = res_repo.get_analytics_table("dtw_run_clusters")
                    self.country_clusters = dict(zip(df_clusters["country"], df_clusters["cluster_id"].astype(int)))
                    archetype_labels = {
                        1: "Catching-Up / Medium-Tech Emerging Economies",
                        2: "Frontier Diversified Innovators",
                        3: "Specialized Industrial Climbers",
                    }
                    self.cluster_archetypes = {
                        str(c): archetype_labels.get(int(cid), f"Cluster {int(cid)}")
                        for c, cid in self.country_clusters.items()
                    }
                except (FileNotFoundError, ValueError):
                    pass

            try:
                self.df_prod = res_repo.get_product_reference()
                desc_col = "hs4_description" if "hs4_description" in self.df_prod.columns else "product_name"
                code_col = "hs4_code" if "hs4_code" in self.df_prod.columns else "product_code"
                self.prod_names = dict(zip(self.df_prod[code_col].astype(str), self.df_prod[desc_col]))
                sec_col = "sector" if "sector" in self.df_prod.columns else "category"
                self.prod_sectors = dict(zip(self.df_prod[code_col].astype(str), self.df_prod[sec_col]))
            except (FileNotFoundError, ValueError):
                self.df_prod = None
                self.prod_names = {}
                self.prod_sectors = {}

            df_year = res_repo.get_layer_a_gravity_panel(year=self.year)
        else:
            self.df_sectors = self.repo.get_sector_distribution()
            self.sector_map = dict(zip(self.df_sectors["sector"], self.df_sectors["Entry_Rate_Pct"]))
            self.df_dtw = self.repo.get_dtw_assignments()
            self.country_clusters = dict(zip(self.df_dtw["Country"], self.df_dtw["Cluster_ID"]))
            self.cluster_archetypes = dict(zip(self.df_dtw["Country"], self.df_dtw["Cluster_Archetype"]))

            try:
                self.df_prod = self.repo.get_product_mapping()
                desc_col = "hs4_description" if "hs4_description" in self.df_prod.columns else "product_name"
                self.prod_names = dict(zip(self.df_prod["hs4_code"].astype(str), self.df_prod[desc_col]))
                self.prod_sectors = dict(zip(self.df_prod["hs4_code"].astype(str), self.df_prod["sector"]))
            except FileNotFoundError:
                self.df_prod = None
                self.prod_names = {}
                self.prod_sectors = {}

            df_year = self.repo.get_gravity_panel(year=self.year)

        self.df_year = df_year.copy()
        self.available_years = sorted({int(y) for y in pd.to_numeric(df_year["year"], errors="coerce").dropna().unique()}) if "year" in df_year.columns else [self.year]
        self.country_macro = (
            df_year.groupby("country")[["rd_expenditure_lag2", "gdp_current_usd_lag2", "trade_openness_lag2"]]
            .mean(numeric_only=True)
            .to_dict(orient="index")
        )

        self.density_lookup = {}
        for _, row in df_year.iterrows():
            c = str(row["country"])
            p = str(row["product_code"])
            if "lagged_density" in row.index and pd.notna(row["lagged_density"]):
                self.density_lookup[(c, p)] = float(row["lagged_density"])
            elif "density_lag2" in row.index and pd.notna(row["density_lag2"]):
                self.density_lookup[(c, p)] = float(row["density_lag2"])
            elif "lagged_density" in df_year.columns or "density_lag2" in df_year.columns:
                self.density_lookup[(c, p)] = None
            else:
                self.density_lookup[(c, p)] = 0.20

    def get_available_sectors(self) -> List[str]:
        if self.prod_sectors:
            return sorted({str(s) for s in self.prod_sectors.values() if pd.notna(s)})
        if not self.df_sectors.empty and "sector" in self.df_sectors.columns:
            return sorted(self.df_sectors["sector"].dropna().astype(str).unique().tolist())
        return []

    def get_products_for_sector(self, sector: Optional[str] = None) -> List[str]:
        codes = set(self.prod_names.keys())
        if not codes and hasattr(self, "df_year") and "product_code" in self.df_year.columns:
            codes = set(self.df_year["product_code"].astype(str).unique().tolist())
        if sector and sector != "All Sectors" and self.prod_sectors:
            codes = {c for c in codes if self.prod_sectors.get(c) == sector}
        return sorted(codes)

    def evaluate_entry_opportunity(self, country: str, product_code: str, risk_appetite: str = "balanced") -> Dict[str, Any]:
        c_code = country.upper()
        p_code = str(product_code)

        if c_code not in self.country_macro:
            raise ValueError(
                f"Country {c_code} not recognized in reference panel "
                f"(Available: {list(self.country_macro.keys())})"
            )

        p_name = self.prod_names.get(p_code, f"HS Code {p_code}")
        sector = self.prod_sectors.get(p_code, "Advanced Technology")
        sector_baseline_rate = float(self.sector_map.get(sector, 4.003))

        macro = self.country_macro[c_code]
        raw_rd = macro.get("rd_expenditure_lag2")
        raw_gdp = macro.get("gdp_current_usd_lag2")
        raw_open = macro.get("trade_openness_lag2")

        has_density_key = (c_code, p_code) in self.density_lookup
        raw_density = self.density_lookup.get((c_code, p_code), 0.22 if not has_density_key else None)

        cluster_id = self.country_clusters.get(c_code, 2)
        archetype = self.cluster_archetypes.get(c_code, "Industrial Innovator")
        threshold_map = {"conservative": 0.08, "balanced": 0.0493, "aggressive": 0.030}
        tau_star = threshold_map.get(risk_appetite.lower(), 0.0493)

        shap_drivers = [
            {"factor": "Trade Openness", "direction": "Positive", "weight": "High (0.334)"},
            {"factor": "Capability Density", "direction": "Positive", "weight": "High (0.276)"},
            {"factor": "National R&D Intensity", "direction": "Context-Dependent", "weight": "Moderate (0.262)"},
            {"factor": "Interaction (Density x R&D)", "direction": "Non-Compensatory", "weight": "Moderate (0.253)"},
        ]

        if not (
            _is_finite_number(raw_rd)
            and _is_finite_number(raw_gdp)
            and float(raw_gdp) > 0
            and _is_finite_number(raw_open)
            and _is_finite_number(raw_density)
        ):
            return {
                "country": c_code,
                "year": self.year,
                "product_code": p_code,
                "product_name": p_name,
                "sector": sector,
                "sector_entry_mobility_pct": sector_baseline_rate,
                "cluster_archetype": archetype,
                "capability_density": round(float(raw_density), 4) if _is_finite_number(raw_density) else None,
                "national_rd_intensity_pct": round(float(raw_rd), 2) if _is_finite_number(raw_rd) else None,
                "calibrated_entry_probability": None,
                "decision_threshold_applied": tau_star,
                "one_year_reversion_hazard_pct": None,
                "strategic_tier": "INSUFFICIENT DATA (N/A)",
                "action_code": "DATA_UNAVAILABLE",
                "actionable_recommendation": "One or more macro or capability density inputs are missing for this selection; missing data is preserved as N/A without zero imputation.",
                "shap_driver_ranking": shap_drivers,
            }

        rd_intensity = float(raw_rd)
        log_gdp = float(np.log(float(raw_gdp)))
        openness = float(raw_open)
        density = float(raw_density)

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
            reversion_hazard = max(15.0, base_reversion - 7.0)

        if density > 0.30:
            reversion_hazard -= 6.0
        elif density < 0.10:
            reversion_hazard += 12.0
        reversion_hazard = float(np.clip(reversion_hazard, 10.0, 65.0))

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
            "year": self.year,
            "product_code": p_code,
            "product_name": p_name,
            "sector": sector,
            "sector_entry_mobility_pct": sector_baseline_rate,
            "cluster_archetype": archetype,
            "capability_density": round(density, 4),
            "national_rd_intensity_pct": round(rd_intensity, 2),
            "calibrated_entry_probability": round(prob, 4),
            "decision_threshold_applied": tau_star,
            "one_year_reversion_hazard_pct": round(reversion_hazard, 2),
            "strategic_tier": tier,
            "action_code": action_code,
            "actionable_recommendation": recommendation,
            "shap_driver_ranking": shap_drivers,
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
        f"    * Capability Density (Omega): {_fmt_num(res.get('capability_density'), decimals=4)} (Benchmark: >= 0.20 required for viable scale)",
        f"    * Sector Entry Mobility:      {_fmt_num(res.get('sector_entry_mobility_pct'), suffix='%', decimals=2)} ({res['sector']})",
        f"    * National R&D Intensity:     {_fmt_num(res.get('national_rd_intensity_pct'), suffix='% of GDP', decimals=2)}",
        subsep,
        "  Risk & Failure Probabilities:",
        f"    * Calibrated Entry Odds:      {_fmt_num(res.get('calibrated_entry_probability'), suffix='%', scale=100.0, decimals=2)} (Threshold: >= {res['decision_threshold_applied'] * 100:.2f}%)",
        f"    * 1-Year Reversion Hazard:    {_fmt_num(res.get('one_year_reversion_hazard_pct'), suffix='%', decimals=2)} (Historical baseline: 33.11%)",
        subsep,
        "  Strategic Playbook Recommendation:",
        f"    {res['actionable_recommendation']}",
        sep,
    ]
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="High-Tech Enterprise Siting & Expansion Risk Advisor")
    parser.add_argument("--country", type=str, default="MYS", help="ISO3 Country code (e.g. MYS, IRL, DEU, USA)")
    parser.add_argument("--product", type=str, default="8542", help="HS-4 Product code (e.g. 8542 for Integrated Circuits)")
    parser.add_argument("--year", type=int, default=2024, help="Panel year (2011-2024)")
    parser.add_argument("--risk-appetite", type=str, default="balanced", choices=["conservative", "balanced", "aggressive"])
    parser.add_argument("--json", action="store_true", help="Output in machine-readable JSON format")
    args = parser.parse_args()

    advisor = HighTechSitingAdvisor(year=args.year)
    result = advisor.evaluate_entry_opportunity(args.country, args.product, args.risk_appetite)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_executive_report(result))

if __name__ == "__main__":
    main()
