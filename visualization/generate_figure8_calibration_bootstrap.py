
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

pred_file = Path("results/machine_learning/test_predictions_untouched.csv")
boot_file = Path(
    "results/final_evidence_verification/bootstrap_dependence_audit/"
    "dependence_aware_bootstrap_results.csv"
)

output = Path("results/figures/figure8_calibration_bootstrap.png")
output.parent.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv(pred_file)
bootstrap = pd.read_csv(boot_file)

y = df["actual_entry"]

models = {
    "B2 Macro": "pred_prob_b2_macro",
    "B4 Firth": "pred_prob_b4_firth",
    "B6 Elastic Net": "pred_prob_b6_elasticnet",
    "B7 XGBoost": "pred_prob_b7_xgboost"
}

# Create figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Panel A: Calibration curves
for name, column in models.items():
    data = pd.DataFrame({
        "actual": y,
        "predicted": df[column]
    })

    data["group"] = pd.qcut(
        data["predicted"], 5, duplicates="drop"
    )

    grouped = data.groupby("group", observed=True).agg(
        predicted=("predicted", "mean"),
        observed=("actual", "mean")
    )

    ax1.plot(
        grouped["predicted"],
        grouped["observed"],
        marker="o",
        linewidth=2,
        label=name
    )

ax1.plot([0, 0.15], [0, 0.15], "--", color="grey",
         label="Perfect calibration")

ax1.set_title("A. Probability Calibration")
ax1.set_xlabel("Mean Predicted Probability")
ax1.set_ylabel("Observed Event Rate")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.25)

# Panel B: B6 - B4 cluster bootstrap
result = bootstrap[
    (bootstrap["comparison"] == "B6 Expanded vs B4 Firth") &
    (bootstrap["resampling_method"] == "trajectory_cp")
].iloc[0]

estimate = result["point_delta_roc"]
lower = result["ci95_roc_lower"]
upper = result["ci95_roc_upper"]
p_value = result["p_value_roc"]

ax2.axvline(0, color="grey", linestyle="--")

ax2.errorbar(
    estimate, 0,
    xerr=[[estimate - lower], [upper - estimate]],
    fmt="o", capsize=7, markersize=8
)

ax2.set_yticks([0])
ax2.set_yticklabels(["B6 - B4"])
ax2.set_xlabel("Difference in ROC-AUC")
ax2.set_title("B. Cluster Bootstrap Comparison")

ax2.text(
    0.05, 0.85,
    f"Estimate: {estimate:+.4f}\n"
    f"95% CI: [{lower:+.4f}, {upper:+.4f}]\n"
    f"p-value: {p_value:.3f}\n"
    f"G = 327",
    transform=ax2.transAxes,
    verticalalignment="top"
)

ax2.grid(axis="x", alpha=0.25)

fig.suptitle(
    "Probability Calibration and Dependence-Aware Bootstrap",
    fontsize=13
)

plt.tight_layout()
plt.savefig(output, dpi=300, bbox_inches="tight")
plt.close()

print("Figure 8 generated successfully:", output)
