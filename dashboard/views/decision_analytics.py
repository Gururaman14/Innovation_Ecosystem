import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components import page_header, section_header, show_table, style_figure
from dashboard.styles import AMBER, BLUE, GREEN
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def render_decision_analytics(df_preds, df_eval, df_audit, frozen_json, analytics_bundle=None):
    page_header(
        "Model evaluation",
        "How should a rare entry event be identified?",
        "High-technology product entry is uncommon in the estimation sample. This section separates official out-of-sample evaluation from exploratory threshold choices, so that model performance is not confused with a user's preferred decision rule.",
    )

    tables = (analytics_bundle or {}).get("tables", {})
    bundle_frozen = (analytics_bundle or {}).get("frozen_threshold_artifact") or frozen_json
    fingerprint = (
        bundle_frozen.get("artifact_metadata", {}).get("validation_data_sha256", "Not available")
        if isinstance(bundle_frozen, dict)
        else "Not available"
    )

    st.markdown(
        f"""
        <div class="insight">
        <b>Evaluation safeguard.</b> Decision thresholds are selected using training-period out-of-fold predictions and then held fixed for the 2019–2024 test period. This avoids selecting a threshold by looking at the test outcomes.
        <div class="small-note" style="margin-top:.5rem">Validation data fingerprint: {fingerprint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header(
        "Official holdout performance",
        "Results below refer to the untouched 2019–2024 holdout sample, evaluated using thresholds selected before test evaluation.",
    )

    opt_res_df = tables.get("threshold_optimization_results")
    if df_eval is not None:
        columns = [
            "Model",
            "Test_ROC_AUC",
            "Test_PR_AUC",
            "Frozen_F1_Threshold",
            "Test_Precision_at_F1",
            "Test_Recall_at_F1",
            "Test_F1_Score",
            "Test_TP_at_F1",
            "Test_FP_at_F1",
            "Frozen_F2_Threshold",
            "Test_Precision_at_F2",
            "Test_Recall_at_F2",
            "Test_F2_Score",
            "Test_TP_at_F2",
            "Test_FP_at_F2",
        ]
        available_columns = [c for c in columns if c in df_eval.columns]
        show_table(df_eval[available_columns])
    elif isinstance(opt_res_df, pd.DataFrame) and not opt_res_df.empty:
        show_table(opt_res_df)
    elif bundle_frozen is not None and isinstance(bundle_frozen, dict) and bundle_frozen:
        st.json(bundle_frozen.get("selected_thresholds", {}))
    else:
        st.warning("The official frozen-threshold evaluation file was not found.")

    with st.expander("Methodological audit: test-tuned versus frozen thresholds"):
        st.markdown(
            "This comparison documents the effect of selecting a threshold on the test set versus selecting it from training out-of-fold predictions. The frozen approach is the appropriate result to report as the official holdout evaluation."
        )
        if df_audit is not None:
            show_table(df_audit)
        else:
            st.info("The threshold audit comparison file was not found.")

    ml_metrics_df = tables.get("ml_model_metrics")
    ml_cv_df = tables.get("ml_cv_folds")
    ml_imp_df = tables.get("ml_feature_importance")
    fold_stab_df = tables.get("threshold_fold_stability")

    if any(isinstance(df, pd.DataFrame) and not df.empty for df in (ml_metrics_df, ml_cv_df, ml_imp_df, fold_stab_df)):
        st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)
        section_header(
            "Predictive validation, feature importance and threshold stability",
            "Chronological cross-validation metrics, nested hyperparameter selection, feature importance and annual threshold stability across 2014–2018 folds.",
        )
        tab_ml, tab_imp, tab_stab = st.tabs(["ML Validation & CV Folds", "Feature Importance", "Fold Threshold Stability"])

        with tab_ml:
            if isinstance(ml_metrics_df, pd.DataFrame) and not ml_metrics_df.empty:
                m_melt = ml_metrics_df.melt(
                    id_vars=[c for c in ("split_type", "model_name") if c in ml_metrics_df.columns],
                    value_vars=[c for c in ("roc_auc", "pr_auc") if c in ml_metrics_df.columns],
                    var_name="Metric",
                    value_name="Score",
                )
                if not m_melt.empty:
                    fig_ml = px.bar(
                        m_melt,
                        x="model_name",
                        y="Score",
                        color="Metric",
                        facet_col="split_type" if "split_type" in m_melt.columns and m_melt["split_type"].nunique() > 1 else None,
                        barmode="group",
                        color_discrete_sequence=[GREEN, BLUE],
                        title="Out-of-fold and holdout discrimination (ROC-AUC and PR-AUC)",
                    )
                    st.plotly_chart(style_figure(fig_ml, 360), width="stretch")
                ml_display_cols = [c for c in ml_metrics_df.columns if c != "config_json"]
                show_table(ml_metrics_df[ml_display_cols])
            if isinstance(ml_cv_df, pd.DataFrame) and not ml_cv_df.empty:
                st.caption("Nested chronological CV inner-loop hyperparameters and validation PR-AUC:")
                show_table(ml_cv_df)

        with tab_imp:
            if isinstance(ml_imp_df, pd.DataFrame) and not ml_imp_df.empty:
                imp_types = sorted(ml_imp_df["importance_type"].dropna().astype(str).unique().tolist()) if "importance_type" in ml_imp_df.columns else []
                sel_imp_type = st.selectbox("Importance metric", imp_types, index=0) if imp_types else None
                imp_sub = ml_imp_df[ml_imp_df["importance_type"] == sel_imp_type].copy() if sel_imp_type else ml_imp_df.copy()
                imp_sub = imp_sub.sort_values("importance_value", ascending=True).tail(15)
                fig_imp = px.bar(
                    imp_sub,
                    x="importance_value",
                    y="feature_name",
                    color="model_name" if "model_name" in imp_sub.columns else None,
                    orientation="h",
                    color_discrete_sequence=[GREEN, BLUE, AMBER],
                    labels={"importance_value": "Importance score", "feature_name": "Feature", "model_name": "Model"},
                    title="Top predictive drivers",
                )
                st.plotly_chart(style_figure(fig_imp, 380), width="stretch")
            else:
                st.info("Feature importance table is unavailable.")

        with tab_stab:
            if isinstance(fold_stab_df, pd.DataFrame) and not fold_stab_df.empty:
                fig_stab = px.line(
                    fold_stab_df.sort_values("validation_year"),
                    x="validation_year",
                    y="opt_f1_threshold",
                    color="model",
                    markers=True,
                    color_discrete_sequence=[GREEN, BLUE, AMBER, "#7A4E48"],
                    labels={"validation_year": "Validation year", "opt_f1_threshold": "Optimal F1 threshold", "model": "Model"},
                    title="Expanding-window F1 threshold trajectory across CV folds",
                )
                st.plotly_chart(style_figure(fig_stab, 350), width="stretch")
                show_table(fold_stab_df)
            else:
                st.info("Fold-level threshold stability table is unavailable.")

    st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)

    section_header(
        "Explore a decision threshold",
        "Change the operating threshold to see how the balance between missed entries and false alarms changes. This is an exploratory simulation and does not replace the official frozen evaluation.",
    )

    model_options = {
        "Elastic Net logistic model (B6)": "pred_prob_b6_elasticnet",
        "Firth penalised logistic model (B4)": "pred_prob_b4_firth",
        "Macro logistic model (B2)": "pred_prob_b2_macro",
        "XGBoost model (B7)": "pred_prob_b7_xgboost",
    }

    col_left, col_right = st.columns([1, 1.8], gap="large")
    with col_left:
        selected_model = st.selectbox("Model", list(model_options.keys()))
        selected_col = model_options[selected_model]
        defaults = {"B6": 0.1213, "B4": 0.0803, "B2": 0.0774, "B7": 0.1330}
        model_code = selected_model.split("(")[-1].replace(")", "") if isinstance(selected_model, str) else "B6"
        default_tau = defaults.get(model_code, 0.1213)
        tau = st.slider("Operating threshold", min_value=0.01, max_value=0.35, value=default_tau, step=0.005)
        cost_ratio = st.slider("Penalty for a missed entry relative to a false alarm", min_value=1.0, max_value=20.0, value=10.0, step=1.0)

    if df_preds is None or df_preds.empty:
        logger.error("Decision analytics: prediction dataset (df_preds) is missing or unreadable")
        st.error("Holdout prediction dataset is missing or unreadable.")
    elif selected_col not in df_preds.columns:
        logger.warning("Decision analytics: prediction column '%s' not found in dataset", selected_col)
        st.error(f"Prediction column not found: {selected_col}")
    elif "actual_entry" not in df_preds.columns:
        logger.error("Decision analytics: ground-truth column 'actual_entry' not found in dataset")
        st.error("Ground-truth column 'actual_entry' not found in prediction dataset.")
    else:
        y_true = df_preds["actual_entry"].values
        y_prob = df_preds[selected_col].values
        y_pred = (y_prob >= tau).astype(int)

        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        f2 = 5 * precision * recall / (4 * precision + recall) if 4 * precision + recall else 0
        total_cost = fp + cost_ratio * fn
        specificity = tn / (tn + fp) if tn + fp else 0

        with col_right:
            result_cols = st.columns(4)
            result_cols[0].metric("Precision", f"{precision*100:.1f}%")
            result_cols[1].metric("Recall", f"{recall*100:.1f}%")
            result_cols[2].metric("F1 score", f"{f1:.3f}")
            result_cols[3].metric("Specificity", f"{specificity*100:.1f}%")

            matrix = pd.DataFrame(
                [[tn, fp], [fn, tp]],
                index=["Observed: no entry", "Observed: entry"],
                columns=["Predicted: no entry", "Predicted: entry"],
            )
            fig = px.imshow(
                matrix,
                text_auto=True,
                color_continuous_scale=["#F2F1EB", "#C8D8CF", GREEN],
                labels={"x": "Model assessment", "y": "Observed outcome", "color": "Count"},
                aspect="auto",
            )
            fig.update_layout(title="Predictions compared with observed outcomes")
            st.plotly_chart(style_figure(fig, 340), width="stretch")

        st.caption(
            f"Threshold: {tau:.3f} · F2 score: {f2:.3f} · "
            f"Asymmetric cost units: {total_cost:,.0f} · "
            f"True positives: {tp} · False positives: {fp} · "
            f"False negatives: {fn} · True negatives: {tn}"
        )
