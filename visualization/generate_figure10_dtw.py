
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load data
file = Path("results/trajectories/dtw_cluster_assignments.csv")
df = pd.read_csv(file)

summary = df.groupby(
    ["Cluster_ID", "Cluster_Archetype"]
).agg(
    Mean_Density=("Mean_Density_2024", "mean"),
    Mean_RD=("RD_Expenditure_2024", "mean"),
    Active_Manufacturing=("Active_HighTech_Products_2024", "mean")
).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

clusters = summary["Cluster_Archetype"]

axes[0].bar(clusters, summary["Mean_Density"])
axes[0].set_title("A. Mean Innovation Density")
axes[0].set_ylabel("Mean Density")
axes[0].tick_params(axis="x", rotation=75)

axes[1].bar(clusters, summary["Mean_RD"])
axes[1].set_title("B. R&D Expenditure")
axes[1].set_ylabel("R&D Expenditure")
axes[1].tick_params(axis="x", rotation=75)

axes[2].bar(clusters, summary["Active_Manufacturing"])
axes[2].set_title(
    "C. Active Manufacturing Products (> $1M)"
)
axes[2].set_ylabel("Mean Active Products (out of 324 HS-4)")
axes[2].tick_params(axis="x", rotation=75)

fig.suptitle("UPGMA Dynamic Time Warping Cluster Profiles", fontsize=14)

fig.text(
    0.5, 0.01,
    "UPGMA cluster means. PAM partition differs (ARI = 0.6075).",
    ha="center",
    fontsize=10
)

plt.tight_layout(rect=[0, 0.06, 1, 0.93])

output = Path("results/figures/figure10_dtw_cluster_profiles.png")
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.close()

print("Figure 10 generated successfully:", output)
print(summary.to_string(index=False))
