import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score

plt.switch_backend('Agg')

ROOT_DIR = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parent.parent.parent))
RESULTS_DIR = ROOT_DIR / 'results'
FIGURES_DIR = RESULTS_DIR / 'figures'
ARTIFACTS_DIR = ROOT_DIR / 'artifacts'

OOF_FILE = RESULTS_DIR / 'machine_learning' / 'training_chronological_oof_predictions.csv'
TEST_FILE = RESULTS_DIR / 'machine_learning' / 'test_predictions_untouched.csv'
FROZEN_FILE = ARTIFACTS_DIR / 'threshold_selection.json'
STABILITY_FILE = RESULTS_DIR / 'decision_analytics' / 'fold_level_threshold_stability.csv'


def set_plot_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 9.5,
        'ytick.labelsize': 9.5,
        'legend.fontsize': 9,
        'figure.titlesize': 14,
        'figure.titleweight': 'bold',
        'axes.grid': True,
        'grid.alpha': 0.35,
        'grid.linestyle': '--'
    })


def generate_figure_pr_f1_vs_threshold():
    if not OOF_FILE.exists() or not FROZEN_FILE.exists():
        print(f"Skipping Figure 1: Missing {OOF_FILE} or {FROZEN_FILE}")
        return

    df_oof = pd.read_csv(OOF_FILE)
    with open(FROZEN_FILE, 'r', encoding='utf-8') as f:
        frozen_data = json.load(f)

    models = [
        ('Model_B2_Macro', 'pred_prob_b2_macro', 'Model B2: Macro Logistic (Lagged Controls)'),
        ('Model_B4_Firth', 'pred_prob_b4_firth', 'Model B4: Firth Penalized Logistic'),
        ('Model_B6_ElasticNet', 'pred_prob_b6_elasticnet', 'Model B6: Elastic Net Logistic (Tuned)'),
        ('Model_B7_XGBoost', 'pred_prob_b7_xgboost', 'Model B7: Regularized XGBoost')
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=300)
    axes = axes.flatten()

    thresholds = np.linspace(0.01, 0.40, 200)

    for i, (m_key, prob_col, m_title) in enumerate(models):
        ax = axes[i]
        y_true = df_oof['actual_entry'].values
        y_prob = df_oof[prob_col].values

        precs, recs, f1s, f2s = [], [], [], []
        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            tp = int(np.sum((y_pred == 1) & (y_true == 1)))
            fp = int(np.sum((y_pred == 1) & (y_true == 0)))
            fn = int(np.sum((y_pred == 0) & (y_true == 1)))

            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            f2 = 5 * p * r / (4 * p + r) if (4 * p + r) > 0 else 0.0

            precs.append(p)
            recs.append(r)
            f1s.append(f1)
            f2s.append(f2)

        ax.plot(thresholds, precs, label='Precision', color='#1f77b4', lw=2)
        ax.plot(thresholds, recs, label='Recall (Sensitivity)', color='#2ca02c', lw=2)
        ax.plot(thresholds, f1s, label='F1-Score (Balanced)', color='#ff7f0e', lw=2.5)
        ax.plot(thresholds, f2s, label='F2-Score (Recall-Weighted)', color='#9467bd', lw=2, linestyle='-.')

        frozen_m = frozen_data['selected_thresholds'].get(m_key, {})
        tau_f1 = frozen_m.get('frozen_threshold_f1', 0.1)
        f1_val = frozen_m.get('training_oof_f1', 0.0)
        tau_f2 = frozen_m.get('frozen_threshold_f2', 0.05)
        f2_val = frozen_m.get('training_oof_f2', 0.0)

        ax.axvline(tau_f1, color='#d62728', linestyle='--', lw=1.8,
                   label=f'Frozen Max F1: tau={tau_f1:.4f} (F1={f1_val:.3f})')
        ax.axvline(tau_f2, color='#8c564b', linestyle=':', lw=1.8,
                   label=f'Frozen Max F2: tau={tau_f2:.4f} (F2={f2_val:.3f})')

        ax.set_title(m_title)
        ax.set_xlabel('Decision Threshold (tau)')
        ax.set_ylabel('Metric Value')
        ax.set_xlim(0.01, 0.40)
        ax.set_ylim(0.0, 1.02)
        ax.legend(loc='upper right', framealpha=0.9)

    plt.suptitle('Training Out-of-Fold (2015-2018) Decision Threshold Optimization\nStrictly Pre-Test Metric Optimization Curves', y=0.99)
    plt.tight_layout()
    out_path = FIGURES_DIR / 'figure_pr_f1_vs_threshold.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def generate_figure_test_roc_pr_curves():
    if not TEST_FILE.exists() or not FROZEN_FILE.exists():
        print(f"Skipping Figure 2: Missing {TEST_FILE} or {FROZEN_FILE}")
        return

    df_test = pd.read_csv(TEST_FILE)

    with open(FROZEN_FILE, 'r', encoding='utf-8') as f:
        frozen_data = json.load(f)

    y_test = df_test['actual_entry'].values
    test_prevalence = np.mean(y_test)

    models = [
        ('Model_B2_Macro', 'pred_prob_b2_macro', 'Model B2 (Macro Logit)', '#1f77b4', '-'),
        ('Model_B4_Firth', 'pred_prob_b4_firth', 'Model B4 (Firth Logit)', '#2ca02c', '--'),
        ('Model_B6_ElasticNet', 'pred_prob_b6_elasticnet', 'Model B6 (Elastic Net)', '#d62728', '-.'),
        ('Model_B7_XGBoost', 'pred_prob_b7_xgboost', 'Model B7 (XGBoost)', '#9467bd', ':')
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

    # ============================================================
    # A. ROC CURVES
    # ============================================================

    ax_roc = axes[0]

    for m_key, prob_col, m_label, color, ls in models:
        y_prob = df_test[prob_col].values

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_score = auc(fpr, tpr)

        ax_roc.plot(
            fpr,
            tpr,
            color=color,
            linestyle=ls,
            lw=2.2,
            label=f'{m_label} (ROC-AUC = {roc_score:.4f})'
        )

        # Frozen F1 threshold operating point
        frozen_m = frozen_data['selected_thresholds'].get(m_key, {})
        tau_f1 = frozen_m.get('frozen_threshold_f1', 0.1)

        pred_f1 = (y_prob >= tau_f1).astype(int)

        tp_f1 = np.sum((pred_f1 == 1) & (y_test == 1))
        fp_f1 = np.sum((pred_f1 == 1) & (y_test == 0))
        fn_f1 = np.sum((pred_f1 == 0) & (y_test == 1))
        tn_f1 = np.sum((pred_f1 == 0) & (y_test == 0))

        tpr_pt = tp_f1 / (tp_f1 + fn_f1) if (tp_f1 + fn_f1) > 0 else 0
        fpr_pt = fp_f1 / (fp_f1 + tn_f1) if (fp_f1 + tn_f1) > 0 else 0

        ax_roc.scatter(
            fpr_pt,
            tpr_pt,
            color=color,
            s=80,
            zorder=5
        )

    ax_roc.plot(
        [0, 1],
        [0, 1],
        color='gray',
        linestyle='--',
        lw=1.5,
        label='Random Guess (AUC = 0.5000)'
    )

    ax_roc.set_title('A. Untouched Test Set ROC Discrimination (2019-2024)')
    ax_roc.set_xlabel('False Positive Rate (1 - Specificity)')
    ax_roc.set_ylabel('True Positive Rate (Recall / Sensitivity)')
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.legend(loc='lower right', framealpha=0.95)

    # ============================================================
    # B. PRECISION-RECALL CURVES
    # ============================================================

    ax_pr = axes[1]

    for m_key, prob_col, m_label, color, ls in models:
        y_prob = df_test[prob_col].values

        precision, recall, _ = precision_recall_curve(
            y_test,
            y_prob
        )

        # Average Precision — consistent with Table 7
        ap_score = average_precision_score(
            y_test,
            y_prob
        )

        ax_pr.plot(
            recall,
            precision,
            color=color,
            linestyle=ls,
            lw=2.2,
            label=f'{m_label} (Average Precision = {ap_score:.4f})'
        )

        # Frozen F1 threshold operating point
        frozen_m = frozen_data['selected_thresholds'].get(m_key, {})
        tau_f1 = frozen_m.get('frozen_threshold_f1', 0.1)

        pred_f1 = (y_prob >= tau_f1).astype(int)

        tp_f1 = np.sum((pred_f1 == 1) & (y_test == 1))
        fp_f1 = np.sum((pred_f1 == 1) & (y_test == 0))
        fn_f1 = np.sum((pred_f1 == 0) & (y_test == 1))

        rec_pt = (
            tp_f1 / (tp_f1 + fn_f1)
            if (tp_f1 + fn_f1) > 0 else 0
        )

        prec_pt = (
            tp_f1 / (tp_f1 + fp_f1)
            if (tp_f1 + fp_f1) > 0 else 0
        )

        ax_pr.scatter(
            rec_pt,
            prec_pt,
            color=color,
            s=90,
            marker='*',
            zorder=5
        )

    ax_pr.axhline(
        test_prevalence,
        color='black',
        linestyle=':',
        lw=1.5,
        label=f'Baseline Event Prevalence ({test_prevalence * 100:.2f}%)'
    )

    ax_pr.set_title('B. Untouched Test Set Precision-Recall Curves (2019-2024)')
    ax_pr.set_xlabel('Recall (Sensitivity)')
    ax_pr.set_ylabel('Precision (Positive Predictive Value)')
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 0.45)
    ax_pr.legend(loc='upper right', framealpha=0.95)

    # ============================================================
    # SAVE FIGURE
    # ============================================================

    plt.suptitle(
        'Chronological Hold-Out Test Set Discrimination & Decision Operating Points\n'
        '(Testing Window: 2019-2024, N = 1,713, 76 Entry Events)',
        y=0.99
    )

    plt.tight_layout()

    out_path = FIGURES_DIR / 'figure_test_roc_pr_curves.png'

    plt.savefig(
        out_path,
        bbox_inches='tight'
    )

    plt.close()

    print(f"Saved: {out_path}")
    
def generate_figure_confusion_matrices_frozen():
    if not TEST_FILE.exists() or not FROZEN_FILE.exists():
        print(f"Skipping Figure 3: Missing {TEST_FILE} or {FROZEN_FILE}")
        return

    df_test = pd.read_csv(TEST_FILE)
    with open(FROZEN_FILE, 'r', encoding='utf-8') as f:
        frozen_data = json.load(f)

    y_test = df_test['actual_entry'].values

    models = [
        ('Model_B2_Macro', 'pred_prob_b2_macro', 'Model B2\n(Macro Logit)'),
        ('Model_B4_Firth', 'pred_prob_b4_firth', 'Model B4\n(Firth Logit)'),
        ('Model_B6_ElasticNet', 'pred_prob_b6_elasticnet', 'Model B6\n(Elastic Net)'),
        ('Model_B7_XGBoost', 'pred_prob_b7_xgboost', 'Model B7\n(XGBoost)')
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=300)

    for col_idx, (m_key, prob_col, m_name) in enumerate(models):
        y_prob = df_test[prob_col].values
        frozen_m = frozen_data['selected_thresholds'].get(m_key, {})

        for row_idx, rule_key in enumerate(['frozen_threshold_f1', 'frozen_threshold_f2']):
            ax = axes[row_idx, col_idx]
            tau = frozen_m.get(rule_key, 0.1)
            rule_label = 'Max F1 (Balanced)' if 'f1' in rule_key else 'Max F2 (Screening)'

            y_pred = (y_prob >= tau).astype(int)
            tp = int(np.sum((y_pred == 1) & (y_test == 1)))
            fp = int(np.sum((y_pred == 1) & (y_test == 0)))
            fn = int(np.sum((y_pred == 0) & (y_test == 1)))
            tn = int(np.sum((y_pred == 0) & (y_test == 0)))

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0

            matrix = np.array([[tn, fp], [fn, tp]])

            cmap = 'Blues' if row_idx == 0 else 'Purples'
            ax.matshow(matrix, cmap=cmap, alpha=0.75)

            total = len(y_test)
            cell_labels = [
                [f"TN\n{tn:,}\n({tn/total*100:.1f}%)", f"FP\n{fp:,}\n({fp/total*100:.1f}%)"],
                [f"FN\n{fn:,}\n({fn/total*100:.1f}%)", f"TP\n{tp:,}\n({tp/total*100:.1f}%)"]
            ]
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, cell_labels[r][c], ha='center', va='center',
                            fontsize=10.5, fontweight='bold', color='black')

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['Pred Non-Entry', 'Pred Entry'], fontsize=9)
            ax.set_yticklabels(['Act Non-Entry', 'Act Entry'], fontsize=9)

            title_text = f"{m_name}\n{rule_label} [tau={tau:.4f}]\nPrec={prec*100:.1f}%, Rec={rec*100:.1f}%"
            ax.set_title(title_text, fontsize=10.5, pad=12)

    plt.suptitle('Untouched Test Set (2019-2024) Confusion Matrices Under Frozen Pre-Test Decision Thresholds\nTop: Balanced F1 Threshold | Bottom: Opportunity Screening F2 Threshold', y=0.99)
    plt.tight_layout()
    out_path = FIGURES_DIR / 'figure_confusion_matrices_frozen.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def generate_figure_fold_threshold_stability():
    if not STABILITY_FILE.exists():
        print(f"Skipping Figure 4: Missing {STABILITY_FILE}")
        return

    df_stab = pd.read_csv(STABILITY_FILE)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    fold_labels = ['Fold 1\n(Val 2015\nN=286, E=8)',
                   'Fold 2\n(Val 2016\nN=303, E=11)',
                   'Fold 3\n(Val 2017\nN=304, E=12)',
                   'Fold 4\n(Val 2018\nN=302, E=6)']

    x = np.arange(len(fold_labels))
    width = 0.20

    models = ['Model_B2_Macro', 'Model_B4_Firth', 'Model_B6_ElasticNet', 'Model_B7_XGBoost']
    colors = ['#1f77b4', '#2ca02c', '#d62728', '#9467bd']
    labels = ['B2 Macro', 'B4 Firth', 'B6 Elastic Net', 'B7 XGBoost']

    ax_a = axes[0]
    for i, (m, col, lbl) in enumerate(zip(models, colors, labels)):
        sub = df_stab[df_stab['Model'] == m]
        vals = [sub[sub['Fold_ID'] == f'Fold_{f}']['Opt_F1_Threshold'].values[0] for f in [1, 2, 3, 4]]
        ax_a.bar(x + (i - 1.5) * width, vals, width=width, label=lbl, color=col, alpha=0.85)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(fold_labels)
    ax_a.set_ylabel('Optimal F1 Threshold (tau*)')
    ax_a.set_title('A. Fold-Specific F1-Optimal Decision Thresholds')
    ax_a.legend(loc='upper right')
    ax_a.grid(True, linestyle='--', alpha=0.4, axis='y')

    ax_b = axes[1]
    summary_rows = []
    for m, col, lbl in zip(models, colors, labels):
        sub = df_stab[df_stab['Model'] == m]
        f1_vals = sub['Opt_F1_Threshold'].values
        summary_rows.append({
            'Model': lbl,
            'Mean': np.mean(f1_vals),
            'Std': np.std(f1_vals, ddof=1),
            'Min': np.min(f1_vals),
            'Max': np.max(f1_vals),
            'Color': col
        })

    y_pos = np.arange(len(summary_rows))
    means = [r['Mean'] for r in summary_rows]
    stds = [r['Std'] for r in summary_rows]
    cols = [r['Color'] for r in summary_rows]

    for i, r in enumerate(summary_rows):
        ax_b.errorbar(r['Mean'], i, xerr=r['Std'], fmt='o', color=r['Color'], ecolor=r['Color'],
                      elinewidth=3, capsize=8, capthick=2, markersize=8)
        ax_b.text(r['Mean'] + r['Std'] + 0.005, i,
                  f"Mean = {r['Mean']:.4f} (+/- {r['Std']:.4f})\nRange: [{r['Min']:.4f}, {r['Max']:.4f}]",
                  va='center', fontsize=9.5, fontweight='bold')

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([r['Model'] for r in summary_rows])
    ax_b.set_xlabel('Decision Threshold Value (tau)')
    ax_b.set_xlim(0.0, 0.28)
    ax_b.set_title('B. Cross-Fold Stability & Estimation Variance (2015-2018)')
    ax_b.grid(True, linestyle='--', alpha=0.4, axis='x')

    plt.suptitle('Chronological Validation Fold-Level Threshold Stability\n(Demonstrating Sample Event Sparsity and Rationale for Aggregate OOF Threshold Pooling)', y=0.99)
    plt.tight_layout()
    out_path = FIGURES_DIR / 'figure_fold_threshold_stability.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def main():
    set_plot_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating Week 1 Threshold Optimization & Leakage Audit Figures...")
    generate_figure_pr_f1_vs_threshold()
    generate_figure_test_roc_pr_curves()
    generate_figure_confusion_matrices_frozen()
    generate_figure_fold_threshold_stability()
    print("All 4 publication figures generated successfully.")


if __name__ == '__main__':
    main()
