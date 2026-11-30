
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from config import RESULTS_DIR, FIGURES_DIR

OOF_FILE = RESULTS_DIR / "machine_learning" / "training_chronological_oof_predictions.csv"
TEST_FILE = RESULTS_DIR / "machine_learning" / "test_predictions_untouched.csv"
FROZEN_FILE = Path("artifacts") / "threshold_selection.json"
STABILITY_FILE = RESULTS_DIR / "decision_analytics" / "fold_level_threshold_stability.csv"

MODELS = [
    ("Model_B2_Macro", "pred_prob_b2_macro", "Model B2 (Macro Logit)", "#1f77b4", "-"),
    ("Model_B4_Firth", "pred_prob_b4_firth", "Model B4 (Firth Logit)", "#2ca02c", "--"),
    ("Model_B6_ElasticNet", "pred_prob_b6_elasticnet", "Model B6 (Elastic Net)", "#d62728", "-."),
    ("Model_B7_XGBoost", "pred_prob_b7_xgboost", "Model B7 (XGBoost)", "#9467bd", ":")
]


def load_frozen():
    with open(FROZEN_FILE, encoding="utf-8") as f:
        return json.load(f)


def set_plot_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
        "figure.titlesize": 14, "figure.titleweight": "bold", "axes.grid": True,
        "grid.alpha": 0.35, "grid.linestyle": "--"
    })


def generate_figure_pr_f1_vs_threshold():
    if not OOF_FILE.exists() or not FROZEN_FILE.exists():
        print(f"Skipping Figure 1: Missing {OOF_FILE} or {FROZEN_FILE}")
        return

    df, frozen = pd.read_csv(OOF_FILE), load_frozen()
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=300)
    thresholds = np.linspace(0.01, 0.40, 200)

    for i, (key, col, name, color, ls) in enumerate(MODELS):
        ax = axes.flatten()[i]
        y, prob = df["actual_entry"].values, df[col].values
        precision, recall, f1s, f2s = [], [], [], []

        for t in thresholds:
            pred = (prob >= t).astype(int)
            tp = np.sum((pred == 1) & (y == 1))
            fp = np.sum((pred == 1) & (y == 0))
            fn = np.sum((pred == 0) & (y == 1))
            p = tp / (tp + fp) if tp + fp else 0
            r = tp / (tp + fn) if tp + fn else 0
            precision.append(p)
            recall.append(r)
            f1s.append(2 * p * r / (p + r) if p + r else 0)
            f2s.append(5 * p * r / (4 * p + r) if 4 * p + r else 0)

        ax.plot(thresholds, precision, label="Precision", color="#1f77b4", lw=2)
        ax.plot(thresholds, recall, label="Recall (Sensitivity)", color="#2ca02c", lw=2)
        ax.plot(thresholds, f1s, label="F1-Score (Balanced)", color="#ff7f0e", lw=2.5)
        ax.plot(thresholds, f2s, label="F2-Score (Recall-Weighted)", color="#9467bd", lw=2, linestyle="-.")
        selected = frozen["selected_thresholds"].get(key, {})
        t1, v1 = selected.get("frozen_threshold_f1", 0.1), selected.get("training_oof_f1", 0)
        t2, v2 = selected.get("frozen_threshold_f2", 0.05), selected.get("training_oof_f2", 0)
        ax.axvline(t1, color="#d62728", linestyle="--", lw=1.8, label=f"Frozen Max F1: tau={t1:.4f} (F1={v1:.3f})")
        ax.axvline(t2, color="#8c564b", linestyle=":", lw=1.8, label=f"Frozen Max F2: tau={t2:.4f} (F2={v2:.3f})")
        ax.set(title=name, xlabel="Decision Threshold (tau)", ylabel="Metric Value", xlim=(0.01, 0.40), ylim=(0, 1.02))
        ax.legend(loc="upper right", framealpha=0.9)

    plt.suptitle("Training Out-of-Fold (2015-2018) Decision Threshold Optimization\nStrictly Pre-Test Metric Optimization Curves", y=0.99)
    plt.tight_layout()
    out = FIGURES_DIR / "figure_pr_f1_vs_threshold.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def generate_figure_test_roc_pr_curves():
    if not TEST_FILE.exists() or not FROZEN_FILE.exists():
        print(f"Skipping Figure 2: Missing {TEST_FILE} or {FROZEN_FILE}")
        return

    df, frozen = pd.read_csv(TEST_FILE), load_frozen()
    y, prevalence = df["actual_entry"].values, df["actual_entry"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

    for key, col, name, color, ls in MODELS:
        prob = df[col].values
        fpr, tpr, _ = roc_curve(y, prob)
        score = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, color=color, linestyle=ls, lw=2.2, label=f"{name} (ROC-AUC = {score:.4f})")
        tau = frozen["selected_thresholds"].get(key, {}).get("frozen_threshold_f1", 0.1)
        pred = (prob >= tau).astype(int)
        tp, fp = np.sum((pred == 1) & (y == 1)), np.sum((pred == 1) & (y == 0))
        fn, tn = np.sum((pred == 0) & (y == 1)), np.sum((pred == 0) & (y == 0))
        axes[0].scatter(fp / (fp + tn), tp / (tp + fn), color=color, s=80, zorder=5)

        precision, recall, _ = precision_recall_curve(y, prob)
        axes[1].plot(recall, precision, color=color, linestyle=ls, lw=2.2,
                     label=f"{name} (PR-AUC = {auc(recall, precision):.4f})")
        axes[1].scatter(tp / (tp + fn), tp / (tp + fp) if tp + fp else 0,
                        color=color, s=90, marker="*", zorder=5)

    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5, label="Random Guess (AUC = 0.5000)")
    axes[0].set(title="A. Untouched Test Set ROC Discrimination (2019-2024)",
                xlabel="False Positive Rate (1 - Specificity)", ylabel="True Positive Rate (Recall / Sensitivity)",
                xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    axes[0].legend(loc="lower right", framealpha=0.95)
    axes[1].axhline(prevalence, color="black", linestyle=":", lw=1.5,
                    label=f"Baseline Event Prevalence ({prevalence*100:.2f}%)")
    axes[1].set(title="B. Untouched Test Set Precision-Recall Curves (2019-2024)",
                xlabel="Recall (Sensitivity)", ylabel="Precision (Positive Predictive Value)",
                xlim=(-0.02, 1.02), ylim=(-0.02, 0.45))
    axes[1].legend(loc="upper right", framealpha=0.95)
    plt.suptitle("Chronological Hold-Out Test Set Discrimination & Decision Operating Points\n(Testing Window: 2019-2024, N = 1,713, 76 Entry Events)", y=0.99)
    plt.tight_layout()
    out = FIGURES_DIR / "figure_test_roc_pr_curves.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def generate_figure_confusion_matrices_frozen():
    if not TEST_FILE.exists() or not FROZEN_FILE.exists():
        print(f"Skipping Figure 3: Missing {TEST_FILE} or {FROZEN_FILE}")
        return

    df, frozen = pd.read_csv(TEST_FILE), load_frozen()
    y = df["actual_entry"].values
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=300)

    for j, (key, col, name, color, ls) in enumerate(MODELS):
        prob = df[col].values
        selected = frozen["selected_thresholds"].get(key, {})

        for i, rule in enumerate(["frozen_threshold_f1", "frozen_threshold_f2"]):
            ax = axes[i, j]
            tau = selected.get(rule, 0.1)
            pred = (prob >= tau).astype(int)
            tp = int(np.sum((pred == 1) & (y == 1)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            fn = int(np.sum((pred == 0) & (y == 1)))
            tn = int(np.sum((pred == 0) & (y == 0)))
            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0
            matrix = np.array([[tn, fp], [fn, tp]])
            ax.matshow(matrix, cmap="Blues" if i == 0 else "Purples", alpha=0.75)
            total = len(y)
            labels = [[f"TN\n{tn:,}\n({tn/total*100:.1f}%)", f"FP\n{fp:,}\n({fp/total*100:.1f}%)"],
                      [f"FN\n{fn:,}\n({fn/total*100:.1f}%)", f"TP\n{tp:,}\n({tp/total*100:.1f}%)"]]

            for r in range(2):
                for c in range(2):
                    ax.text(c, r, labels[r][c], ha="center", va="center", fontsize=10.5, fontweight="bold", color="black")

            rule_name = "Max F1 (Balanced)" if "f1" in rule else "Max F2 (Screening)"
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Non-Entry", "Pred Entry"], fontsize=9)
            ax.set_yticklabels(["Act Non-Entry", "Act Entry"], fontsize=9)
            ax.set_title(f"{name}\n{rule_name} [tau={tau:.4f}]\nPrec={precision*100:.1f}%, Rec={recall*100:.1f}%", fontsize=10.5, pad=12)

    plt.suptitle("Untouched Test Set (2019-2024) Confusion Matrices Under Frozen Pre-Test Decision Thresholds\nTop: Balanced F1 Threshold | Bottom: Opportunity Screening F2 Threshold", y=0.99)
    plt.tight_layout()
    out = FIGURES_DIR / "figure_confusion_matrices_frozen.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def generate_figure_fold_threshold_stability():
    if not STABILITY_FILE.exists():
        print(f"Skipping Figure 4: Missing {STABILITY_FILE}")
        return

    df = pd.read_csv(STABILITY_FILE)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    folds = ["Fold 1\n(Val 2015\nN=286, E=8)", "Fold 2\n(Val 2016\nN=303, E=11)",
             "Fold 3\n(Val 2017\nN=304, E=12)", "Fold 4\n(Val 2018\nN=302, E=6)"]
    x, width = np.arange(4), 0.20
    models = ["Model_B2_Macro", "Model_B4_Firth", "Model_B6_ElasticNet", "Model_B7_XGBoost"]
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    labels = ["B2 Macro", "B4 Firth", "B6 Elastic Net", "B7 XGBoost"]

    for i, (model, color, label) in enumerate(zip(models, colors, labels)):
        sub = df[df["Model"] == model]
        vals = [sub[sub["Fold_ID"] == f"Fold_{f}"]["Opt_F1_Threshold"].values[0] for f in [1, 2, 3, 4]]
        axes[0].bar(x + (i - 1.5) * width, vals, width=width, label=label, color=color, alpha=0.85)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(folds)
    axes[0].set_ylabel("Optimal F1 Threshold (tau*)")
    axes[0].set_title("A. Fold-Specific F1-Optimal Decision Thresholds")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.4, axis="y")

    summary = []
    for model, color, label in zip(models, colors, labels):
        vals = df[df["Model"] == model]["Opt_F1_Threshold"].values
        summary.append({"Model": label, "Mean": np.mean(vals), "Std": np.std(vals, ddof=1),
                        "Min": np.min(vals), "Max": np.max(vals), "Color": color})

    for i, row in enumerate(summary):
        axes[1].errorbar(row["Mean"], i, xerr=row["Std"], fmt="o", color=row["Color"],
                         ecolor=row["Color"], elinewidth=3, capsize=8, capthick=2, markersize=8)
        axes[1].text(row["Mean"] + row["Std"] + 0.005, i,
                     f"Mean = {row['Mean']:.4f} (+/- {row['Std']:.4f})\nRange: [{row['Min']:.4f}, {row['Max']:.4f}]",
                     va="center", fontsize=9.5, fontweight="bold")

    axes[1].set_yticks(np.arange(4))
    axes[1].set_yticklabels([row["Model"] for row in summary])
    axes[1].set_xlabel("Decision Threshold Value (tau)")
    axes[1].set_xlim(0, 0.28)
    axes[1].set_title("B. Cross-Fold Stability & Estimation Variance (2015-2018)")
    axes[1].grid(True, linestyle="--", alpha=0.4, axis="x")
    plt.suptitle("Chronological Validation Fold-Level Threshold Stability\n(Demonstrating Sample Event Sparsity and Rationale for Aggregate OOF Threshold Pooling)", y=0.99)
    plt.tight_layout()
    out = FIGURES_DIR / "figure_fold_threshold_stability.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def main():
    set_plot_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating Week 1 Threshold Optimization & Leakage Audit Figures...")
    generate_figure_pr_f1_vs_threshold()
    generate_figure_test_roc_pr_curves()
    generate_figure_confusion_matrices_frozen()
    generate_figure_fold_threshold_stability()
    print("All 4 publication figures generated successfully.")


if __name__ == "__main__":
    main()
