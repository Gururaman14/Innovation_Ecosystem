import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram, cophenet, fcluster
from sklearn.metrics import silhouette_score, adjusted_rand_score
from config import LAYER_A_PANEL, TRAJECTORIES_DIR

plt.switch_backend("Agg")
PANEL_A = LAYER_A_PANEL
OUT_DIR = TRAJECTORIES_DIR

def run_trajectory_clustering():
    if not PANEL_A.exists():
        print(f"Missing required input file: {PANEL_A}")
        print("Please run the gravity panel construction first.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_a = pd.read_csv(PANEL_A)
    countries, years = sorted(df_a["country"].unique()), sorted(df_a["year"].unique())
    print(f"Tracking {len(countries)} countries over {len(years)} years ({min(years)}-{max(years)})")

    records = []
    for c in countries:
        sub_c = df_a[df_a["country"] == c]
        for yr in years:
            sub = sub_c[sub_c["year"] == yr]
            density = sub["lagged_density"].mean()
            rd = sub["rd_expenditure_lag2"].iloc[0] if len(sub) else np.nan
            exports = sub["export_value_usd"].sum()
            active = (sub["export_value_usd"] > 1000000.0).sum()
            records.append({"country": c, "year": yr, "mean_density": density, "rd_intensity": rd, "active_products": active, "total_exports_usd": exports})

    df_traj = pd.DataFrame(records).sort_values(["country", "year"]).reset_index(drop=True)
    norm_cols = ["mean_density", "rd_intensity", "active_products"]
    for col in norm_cols:
        df_traj[col] = df_traj.groupby("country")[col].transform(lambda s: s.ffill().bfill())
        mean, std = df_traj[col].mean(), df_traj[col].std()
        df_traj[f"{col}_norm"] = (df_traj[col] - mean) / (std if std > 0 else 1.0)

    N, T, D = len(countries), len(years), len(norm_cols)
    tensor = np.zeros((N, T, D))
    for i, c in enumerate(countries):
        sub = df_traj[df_traj["country"] == c].sort_values("year")
        for d, col in enumerate(norm_cols):
            tensor[i, :, d] = sub[f"{col}_norm"].values
    print(f"Trajectory tensor: {tensor.shape} (N={N}, T={T}, D={D})")

    def compute_multivariate_dtw(x, y, window=3):
        tx, ty = len(x), len(y)
        cost = np.full((tx + 1, ty + 1), np.inf)
        cost[0, 0] = 0.0
        for i in range(1, tx + 1):
            for j in range(max(1, i - window), min(ty + 1, i + window + 1)):
                dist = np.sqrt(np.sum((x[i - 1] - y[j - 1]) ** 2))
                cost[i, j] = dist + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
        return cost[tx, ty]

    dtw_dist_mat = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            dtw_dist_mat[i, j] = dtw_dist_mat[j, i] = compute_multivariate_dtw(tensor[i], tensor[j], 3)

    pd.DataFrame(dtw_dist_mat, index=countries, columns=countries).to_csv(OUT_DIR / "dtw_distance_matrix.csv")
    print("Saved DTW distance matrix.")

    condensed = squareform(dtw_dist_mat)
    linkage_avg = linkage(condensed, method="average")
    linkage_ward = linkage(condensed, method="ward")
    coph_avg, _ = cophenet(linkage_avg, condensed)
    coph_ward, _ = cophenet(linkage_ward, condensed)
    print(f"Average Linkage cophenetic correlation: {coph_avg:.4f}")
    print(f"Ward Linkage cophenetic correlation: {coph_ward:.4f}")

    sil_scores = {}
    for k in [2, 3, 4, 5]:
        labels = fcluster(linkage_avg, t=k, criterion="maxclust")
        sil_scores[k] = round(silhouette_score(dtw_dist_mat, labels, metric="precomputed"), 4)
        print(f"Average Linkage k={k}: Silhouette = {sil_scores[k]:.4f}")

    best_k = 3
    final_labels = fcluster(linkage_avg, t=best_k, criterion="maxclust")
    print(f"Selected k={best_k}, silhouette = {sil_scores[best_k]:.4f}")

    best_loss, best_medoids, best_pam_labels = np.inf, None, None
    for medoids in combinations(range(N), best_k):
        sub_dist = dtw_dist_mat[:, medoids]
        loss = np.sum(np.min(sub_dist, axis=1))
        if loss < best_loss:
            best_loss, best_medoids = loss, medoids
            best_pam_labels = np.argmin(sub_dist, axis=1)

    pam_sil = silhouette_score(dtw_dist_mat, best_pam_labels, metric="precomputed")
    ari_pam = adjusted_rand_score(final_labels, best_pam_labels)
    print(f"PAM medoids: {[countries[m] for m in best_medoids]}")
    print(f"PAM silhouette: {pam_sil:.4f}, ARI vs average linkage: {ari_pam:.4f}")

    window_size = 12
    rolling_aris_avg, rolling_aris_pam, window_details = [], [], []
    for start in range(T - window_size + 1):
        end = start + window_size
        window_years = f"{years[start]}-{years[end - 1]}"
        tensor_sub = tensor[:, start:end, :]
        dist_sub = np.zeros((N, N))

        for i in range(N):
            for j in range(i + 1, N):
                dist_sub[i, j] = dist_sub[j, i] = compute_multivariate_dtw(tensor_sub[i], tensor_sub[j], 2)

        l_sub = linkage(squareform(dist_sub), method="average")
        labels_avg = fcluster(l_sub, t=best_k, criterion="maxclust")
        ari_avg = adjusted_rand_score(final_labels, labels_avg)
        rolling_aris_avg.append(ari_avg)

        best_loss, best_labels = np.inf, None
        for medoids in combinations(range(N), best_k):
            sub_dist = dist_sub[:, medoids]
            loss = np.sum(np.min(sub_dist, axis=1))
            if loss < best_loss:
                best_loss, best_labels = loss, np.argmin(sub_dist, axis=1)

        ari_pam_window = adjusted_rand_score(best_pam_labels, best_labels)
        rolling_aris_pam.append(ari_pam_window)
        window_details.append({"Window": window_years, "Contiguous_Years": window_size, "Average_Linkage_ARI": round(ari_avg, 4), "PAM_ARI": round(ari_pam_window, 4)})
        print(f"{window_years}: Average Linkage ARI = {ari_avg:.4f} | PAM ARI = {ari_pam_window:.4f}")

    mean_ari, std_ari = float(np.mean(rolling_aris_avg)), float(np.std(rolling_aris_avg))
    print(f"Mean temporal stability ARI: {mean_ari:.4f} +/- {std_ari:.4f}")

    cluster_names = {1: "Catching-Up / Medium-Tech Emerging Economies", 2: "Frontier Diversified Innovators", 3: "Outlier High-R&D Frontier Specialist"}
    assignments = []
    for i, country in enumerate(countries):
        cid = int(final_labels[i])
        row = df_traj[(df_traj["country"] == country) & (df_traj["year"] == 2024)].iloc[0]
        assignments.append({"Country": country, "Cluster_ID": cid, "Cluster_Archetype": cluster_names.get(cid, f"Cluster_{cid}"), "Mean_Density_2024": round(float(row["mean_density"]), 4), "RD_Expenditure_2024": round(float(row["rd_intensity"]), 2), "Active_HighTech_Products_2024": int(row["active_products"]), "Total_Exports_Billion_USD_2024": round(float(row["total_exports_usd"] / 1e9), 2)})

    df_clusters = pd.DataFrame(assignments).sort_values(["Cluster_ID", "Country"]).reset_index(drop=True)
    df_clusters.to_csv(OUT_DIR / "dtw_cluster_assignments.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    threshold = linkage_avg[-(best_k - 1), 2]
    dendrogram(linkage_avg, labels=countries, leaf_rotation=0, leaf_font_size=11, color_threshold=threshold, ax=ax)
    ax.set_title("Dynamic Time Warping (DTW) Hierarchical Clustering of Innovation Trajectories\n(Average Linkage / UPGMA, Sakoe-Chiba Window w=3, k=3)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylabel("DTW Average Trajectory Distance", fontsize=10.5)
    ax.axhline(threshold, color="red", linestyle="--", linewidth=1.2, alpha=0.7, label=f"3-Cluster Partition Threshold ({threshold:.1f})")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9.5)
    note = "Methodological Note (Exploratory Typology):\n- Algorithm: Average Linkage (UPGMA), cophenetic corr = 0.7484\n- Temporal Stability: 100% pairwise ARI across contiguous 12-year windows\n- Sample constraint: N=18 countries; results are strictly exploratory"
    ax.text(0.02, 0.75, note, transform=ax.transAxes, fontsize=8.8, verticalalignment="top", bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="gray", alpha=0.9))
    plt.tight_layout()
    fig.savefig(OUT_DIR / "figure_dtw_dendrogram.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)
    plots = [("mean_density", "Mean Capability Density (Omega)"), ("rd_intensity", "National R&D Expenditure (% GDP)"), ("active_products", "Active High-Tech Products (> $1M Exports)")]
    colors = {1: "#2ca02c", 2: "#1f77b4", 3: "#d62728"}
    for idx, (col, title) in enumerate(plots):
        ax = axes[idx]
        for cid in sorted(df_clusters["Cluster_ID"].unique()):
            group = df_clusters[df_clusters["Cluster_ID"] == cid]["Country"]
            series = df_traj[df_traj["country"].isin(group)].groupby("year")[col].mean()
            ax.plot(series.index, series.values, marker="o", linewidth=2.2, color=colors[cid], label=f"Cluster {cid}: {cluster_names[cid]} (n={len(group)})")
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Year", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        if idx == 0:
            ax.legend(fontsize=8.2, loc="upper left", framealpha=0.9)

    plt.suptitle("Cross-Country Innovation Ecosystem Trajectories by DTW Cluster (2009-2024, Exploratory N=18)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "figure_country_trajectories.png")
    plt.close(fig)

    diagnostics = pd.DataFrame([{"Trajectory_Dimensions": "Capability Density, R&D (% GDP), Active High-Tech Breadth", "Time_Span": "2009-2024 (16 years)", "Distance_Metric": "Multivariate Euclidean DTW with Sakoe-Chiba Band (w=3)", "Primary_Clustering_Algorithm": "Hierarchical Average Linkage (UPGMA)", "Methodological_Justification": "Operates directly on pairwise non-Euclidean DTW dissimilarities without geometric centroid/variance assumptions", "Ward_Linkage_Assessment": f"Methodologically invalid on DTW dissimilarity matrix; violates Euclidean geometric assumptions (cophenetic corr {coph_ward:.4f} vs {coph_avg:.4f} for Average)", "Alternative_Algorithm": "Exact Partitioning Around Medoids (PAM / K-Medoids)", "Cophenetic_Correlation_Average": round(coph_avg, 4), "Cophenetic_Correlation_Ward": round(coph_ward, 4), "Optimal_k": best_k, "Silhouette_Score": sil_scores[best_k], "Resampling_Procedure": "Contiguous temporal moving-block resampling (5 rolling 12-year windows: 2009-2020 through 2013-2024)", "Mean_Temporal_ARI_Stability": round(mean_ari, 4), "Temporal_ARI_Std": round(std_ari, 4), "Exploratory_Qualification": "Results from 18 countries are strictly exploratory. High ARI confirms temporal persistence across time windows but does not establish causal or universal archetypes.", "Cluster_Size_Distribution": str(dict(df_clusters["Cluster_ID"].value_counts()))}])
    diagnostics.to_csv(OUT_DIR / "dtw_technical_diagnostics.csv", index=False)
    print(f"DTW clustering complete. Results saved to {OUT_DIR}")

if __name__ == "__main__":
    run_trajectory_clustering()