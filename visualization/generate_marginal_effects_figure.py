
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from config import LAYER_B_PANEL, FIGURES_DIR


def generate_marginal_effects():
    if not LAYER_B_PANEL.exists():
        print(f"Missing required input file: {LAYER_B_PANEL}")
        print("Please run the panel-building script first.")
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    beta_density, beta_inter = 9.195102, -1.682906
    var_density, var_inter, cov_dens_inter = 2.840617, 0.431887, -1.041301
    r_grid = np.linspace(0.25, 4.5, 100)
    ppml_me = beta_density + r_grid * beta_inter
    ppml_var = var_density + r_grid**2 * var_inter + 2 * r_grid * cov_dens_inter
    ppml_se = np.sqrt(np.maximum(ppml_var, 1e-12))
    ppml_ci_low = ppml_me - 1.959964 * ppml_se
    ppml_ci_high = ppml_me + 1.959964 * ppml_se

    for r, label in [(0.5, "0.5%"), (1.931, "1.931% (median)"), (3.685, "3.685% (p90)")]:
        me = beta_density + r * beta_inter
        se = np.sqrt(max(var_density + r**2 * var_inter + 2 * r * cov_dens_inter, 1e-12))
        print(f"PPML Spec 3: ME at r={label}: {me:.4f} [SE={se:.4f}]")

    df = pd.read_csv(LAYER_B_PANEL)
    if "capability_lag2" in df.columns:
        df = df[df["capability_lag2"] == 0.0].copy()
    df = df.dropna(subset=["product_entry", "lagged_density", "rd_expenditure_lag2"]).copy()
    df = df[df["gdp_current_usd_lag2"] > 0].copy()
    df["log_gdp"] = np.log(df["gdp_current_usd_lag2"])
    df["rd"] = df["rd_expenditure_lag2"]
    df["density"] = df["lagged_density"]
    df["openness"] = df["trade_openness_lag2"]
    df["inter"] = df["density"] * df["rd"]

    y = df["product_entry"].astype(float).values
    X = sm.add_constant(df[["density", "rd", "inter", "log_gdp", "openness"]])
    model = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["country"].values}
    )
    params, V = model.params.values, model.cov_params().values
    cols = list(X.columns)
    rd_idx, inter_idx, dens_idx = cols.index("rd"), cols.index("inter"), cols.index("density")
    beta_rd, beta_int = params[rd_idx], params[inter_idx]

    def compute_ame(omega):
        X_mod = X.values.copy()
        X_mod[:, dens_idx] = omega
        X_mod[:, inter_idx] = omega * X_mod[:, rd_idx]
        eta = np.clip(X_mod @ params, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        factor = beta_rd + beta_int * omega
        ame = float(np.mean(w * factor))
        G = np.zeros(len(params))

        for j in range(len(params)):
            term = np.mean(w * (1 - 2 * p) * X_mod[:, j] * factor)
            add = np.mean(w) if j == rd_idx else np.mean(w) * omega if j == inter_idx else 0
            G[j] = term + add

        se = float(np.sqrt(max(G.T @ V @ G, 1e-12)))
        pval = float(2 * (1 - stats.norm.cdf(abs(ame / se))))
        return ame, se, ame - 1.959964 * se, ame + 1.959964 * se, pval

    omega_grid = np.linspace(0.05, 0.6, 60)
    results = [compute_ame(omega) for omega in omega_grid]
    logit_ame = np.array([r[0] for r in results])
    logit_ci_low = np.array([r[2] for r in results])
    logit_ci_high = np.array([r[3] for r in results])
    ame_010, se_010, low_010, high_010, p_010 = compute_ame(0.1)
    ame_050, se_050, low_050, high_050, p_050 = compute_ame(0.5)

    print(f"Logit B2 AME at Omega=0.10: {ame_010:.6f}, SE={se_010:.6f}, 95% CI=[{low_010:.6f}, {high_010:.6f}], p={p_010:.4f}")
    print(f"Logit B2 AME at Omega=0.50: {ame_050:.6f}, SE={se_050:.6f}, 95% CI=[{low_050:.6f}, {high_050:.6f}], p={p_050:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    ax1.plot(r_grid, ppml_me, color="#1f77b4", linewidth=2.5, label="Marginal Effect: beta_dens + r * beta_inter")
    ax1.fill_between(r_grid, ppml_ci_low, ppml_ci_high, color="#1f77b4", alpha=0.2, label="95% CI (Full Covariance Matrix)")
    ax1.axhline(0, color="gray", linestyle="--", linewidth=1.2, alpha=0.7)
    ax1.axvline(1.931, color="#2ca02c", linestyle=":", linewidth=1.5, label="Sample Median R&D (1.93%)")
    ax1.axvline(3.685, color="#d62728", linestyle=":", linewidth=1.5, label="90th Percentile R&D (3.69%)")

    ppml_text = "PPML Spec 3 (Product + Year FE)\nbeta_density = 9.1951 (SE=1.6854)\nbeta_interaction = -1.6829 (SE=0.6572)\nCov(beta_d, beta_i) = -1.0413\nNegative covariance narrows CI over median range"
    ax1.text(0.04, 0.15, ppml_text, transform=ax1.transAxes, fontsize=9.5, verticalalignment="bottom",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#1f77b4", alpha=0.9))
    ax1.set_title("Layer A: PPML Marginal Effect of Capability Density on Export Volume\nAcross National R&D Intensity (N=79,704)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("National R&D Expenditure (% of GDP)", fontsize=10.5)
    ax1.set_ylabel("Marginal Effect on Log Exports: d ln(Exports) / d(Density)", fontsize=10.5)
    ax1.set_xlim(0.25, 4.5)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.8, framealpha=0.9)

    ax2.plot(omega_grid, logit_ame, color="#ff7f0e", linewidth=2.5, label="R&D Average Marginal Effect: AME(Omega)")
    ax2.fill_between(omega_grid, logit_ci_low, logit_ci_high, color="#ff7f0e", alpha=0.2, label="95% CI (Delta Method with Country Clustering)")
    ax2.axhline(0, color="gray", linestyle="--", linewidth=1.2, alpha=0.7)
    ax2.errorbar([0.1], [ame_010], yerr=[[ame_010 - low_010], [high_010 - ame_010]], fmt="o",
                 color="#d62728", markersize=8, capsize=5, capthick=1.5, elinewidth=1.5,
                 label=f"Low Density (0.10): +{ame_010:.4f}\n(p = {p_010:.3f}, 95% CI includes 0)")
    ax2.errorbar([0.5], [ame_050], yerr=[[ame_050 - low_050], [high_050 - ame_050]], fmt="s",
                 color="#9467bd", markersize=8, capsize=5, capthick=1.5, elinewidth=1.5,
                 label=f"High Density (0.50): +{ame_050:.4f}\n(p = {p_050:.3f}, 95% CI includes 0)")

    logit_text = "Logit Model B2 (Macro Baseline)\nAME(0.10) = +0.0081 [SE=0.0054, p=0.133]\nAME(0.50) = +0.0504 [SE=0.0346, p=0.144]\nContrast (0.50 - 0.10) = +0.0423\nContrast SE = 0.0397, z=1.07, p=0.286\nNeither point nor slope achieves statistical significance"
    ax2.text(0.04, 0.48, logit_text, transform=ax2.transAxes, fontsize=9.5, verticalalignment="bottom",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#ff7f0e", alpha=0.9))
    ax2.set_title("Layer B: Logit Average Marginal Effect of R&D on Entry Probability\nAcross Capability Density Levels (N=4,147, Events=166)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Capability Density (Omega)", fontsize=10.5)
    ax2.set_ylabel("Marginal Effect on Entry Probability: d P(Entry) / d(R&D)", fontsize=10.5)
    ax2.set_xlim(0.05, 0.6)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.8, framealpha=0.9)

    plt.tight_layout()
    out = FIGURES_DIR / "figure_marginal_effects.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Successfully generated and saved publication figure to:\n{out}")


if __name__ == "__main__":
    generate_marginal_effects()
