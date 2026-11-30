
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from config import RESULTS_DIR, FIGURES_DIR

COMP_FILE = RESULTS_DIR / "machine_learning" / "ml_improvement_comparison.csv"
COUNTRY_FILE = RESULTS_DIR / "machine_learning" / "ml_improvement_country_breakdown.csv"
OUT_FIG = FIGURES_DIR / "figure_ml_improvement.png"


def generate_ml_figures():
    comp_file = COMP_FILE if COMP_FILE.exists() else RESULTS_DIR / "week6" / "final" / "improvement" / "ml_improvement_comparison.csv"
    country_file = COUNTRY_FILE if COUNTRY_FILE.exists() else RESULTS_DIR / "week6" / "final" / "improvement" / "ml_improvement_country_breakdown.csv"

    if not comp_file.exists() or not country_file.exists():
        print(f"Missing required input files:\nComparison: {comp_file}\nCountry breakdown: {country_file}")
        print("Please run scripts/run_nested_ml.py first.")
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_comp, df_c = pd.read_csv(comp_file), pd.read_csv(country_file)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    plt.subplots_adjust(hspace=0.28, wspace=0.22)

    markers = {"Logistic_Standard": "o", "Logistic_Tuned_C": "s", "Logistic_Balanced": "^",
               "Random_Forest": "D", "XGBoost_Regularized": "v", "Baseline_Always_Negative": "X"}
    colors = {"Logistic_Standard": "#1f77b4", "Logistic_Tuned_C": "#2ca02c",
              "Logistic_Balanced": "#ff7f0e", "Random_Forest": "#8c564b",
              "XGBoost_Regularized": "#9467bd", "Baseline_Always_Negative": "black"}
    win = df_comp[df_comp["Decision_Rule_Key"] == "Logistic_Tuned_C_Inner_Rec50"].iloc[0]

    ax = axes[0, 0]
    for _, row in df_comp.iterrows():
        model = row["Model"]
        ax.scatter(row["False_Positives_FP"], row["Recall_Sensitivity"] * 100,
                   color=colors.get(model, "gray"), marker=markers.get(model, "o"), s=80, alpha=0.85)

    ax.scatter(win["False_Positives_FP"], win["Recall_Sensitivity"] * 100,
               color="#d62728", marker="*", s=250, zorder=5,
               label="Recommended Defensible Model (Tuned C, Target Rec>=50%)")
    ax.annotate("Recommended Model\n97 Entries Detected (58.4%)\nFP=1,105, Prec=8.1%",
                xy=(win["False_Positives_FP"], win["Recall_Sensitivity"] * 100),
                xytext=(win["False_Positives_FP"] - 500, win["Recall_Sensitivity"] * 100 + 6),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#d62728"),
                fontweight="bold", fontsize=9, color="#d62728")
    ax.annotate("Baseline Fixed tau=0.50\n(0 Entries Detected, FP=0)", xy=(0, 0),
                xytext=(120, 10), arrowprops=dict(arrowstyle="->", lw=1.5, color="black"),
                fontsize=8.5, fontweight="bold")
    ax.set_title("A. Product-Entry Detection vs. False-Positive Burden", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Count (FP out of 3,981 non-entries)", fontsize=10.5)
    ax.set_ylabel("Genuine Entry Recall (%) [Out of 166]", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[0, 1]
    for _, row in df_comp.iterrows():
        model = row["Model"]
        ax.scatter(row["Balanced_Accuracy"] * 100, row["F1_Score"],
                   color=colors.get(model, "gray"), marker=markers.get(model, "o"), s=80, alpha=0.85)

    ax.scatter(win["Balanced_Accuracy"] * 100, win["F1_Score"],
               color="#d62728", marker="*", s=250, zorder=5,
               label="Recommended Model (F1=0.1418, BalAcc=65.3%)")
    ax.annotate(f"Peak F1 Trade-Off\nF1={win['F1_Score']:.4f}, BalAcc={win['Balanced_Accuracy'] * 100:.1f}%",
                xy=(win["Balanced_Accuracy"] * 100, win["F1_Score"]),
                xytext=(win["Balanced_Accuracy"] * 100 - 8, win["F1_Score"] + 0.012),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#d62728"),
                fontweight="bold", fontsize=9, color="#d62728")
    ax.set_title("B. Overall Trade-Off: F1-Score vs. Balanced Accuracy", fontsize=12, fontweight="bold")
    ax.set_xlabel("Balanced Accuracy (%)", fontsize=10.5)
    ax.set_ylabel("F1-Score", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=8.5)

    ax = axes[1, 0]
    x = np.arange(len(df_c))
    width = 0.38
    ax.bar(x - width / 2, df_c["Actual_Entries"], width, label="Actual Entries (Total 166)",
           color="#4a7bb7", alpha=0.85)
    ax.bar(x + width / 2, df_c["TP_Rec50"], width, label="Detected Entries (Total 97, 58.4%)",
           color="#2ca02c", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(df_c["Country"], rotation=45, ha="right", fontsize=9)
    ax.set_title("C. Genuine Entries vs. Detected by Held-Out Country", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Entry Events", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.4, axis="y")

    ax = axes[1, 1]
    valid_c = df_c.dropna(subset=["ROC_AUC"]).sort_values("ROC_AUC", ascending=True)
    y = np.arange(len(valid_c))
    ax.barh(y, valid_c["ROC_AUC"], color="#5c92c9", alpha=0.85)

    for i, value in enumerate(valid_c["ROC_AUC"]):
        ax.text(value + 0.01, i, f"{value:.3f}", va="center", fontsize=8.5)

    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1.5, label="Random Guess (0.50)")
    ax.set_yticks(y)
    ax.set_yticklabels(valid_c["Country"], fontsize=9)
    ax.set_xlim(0.35, 1.0)
    ax.set_title("D. Within-Country Ranking Discrimination (ROC-AUC)", fontsize=12, fontweight="bold")
    ax.set_xlabel("ROC-AUC Score within Held-Out Country", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4, axis="x")
    ax.legend(loc="lower right", fontsize=8.5)

    plt.suptitle("Nested Country-Grouped Machine Learning Improvement: Product-Entry Detection",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved publication figure to: {OUT_FIG}")


if __name__ == "__main__":
    generate_ml_figures()
