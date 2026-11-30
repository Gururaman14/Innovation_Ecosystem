import streamlit as st
import pandas as pd
import plotly.express as px

from src.utils.logger import get_logger
from dashboard.styles import (
    BG,
    SURFACE,
    INK,
    MUTED,
    LINE,
    GREEN,
    BLUE,
    AMBER,
    apply_custom_styles,
)
from dashboard.components import (
    page_header,
    section_header,
    stat_card,
    style_figure,
    show_table,
)
from dashboard.data_loader import load_cached_data
from dashboard.views.overview import render_overview
from dashboard.views.trajectories import render_trajectories
from dashboard.views.siting import render_enterprise_siting
from dashboard.views.policy_simulator import render_policy_simulator

logger = get_logger("dashboard")

st.set_page_config(
    page_title="Innovation Ecosystem Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    if "app_initialized" not in st.session_state:
        st.session_state["app_initialized"] = True
        logger.info("Innovation Ecosystem Intelligence dashboard session initialized")
except Exception:
    pass

apply_custom_styles()


df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json = load_cached_data()


st.sidebar.markdown(
    """
    <div class="brand">Innovation Ecosystem<br>Intelligence</div>
    <div class="brand-note">A research platform for understanding technological capability and high-technology product entry</div>
    """,
    unsafe_allow_html=True,
)

nav = st.sidebar.radio(
    "EXPLORE THE RESEARCH",
    [
        "Overview",
        "Enterprise Siting",
        "R&D Policy Simulator",
        "Decision Analytics",
        "Innovation Trajectories",
    ],
    label_visibility="visible",
)

st.sidebar.markdown('<hr class="soft-rule">', unsafe_allow_html=True)

st.sidebar.markdown(
    """
    <div class="small-note">
    <b>Study coverage</b><br>
    18 economies · 2009–2024<br>
    324 reference products<br>
    24 high-technology products
    <br><br>
    <b>Methods</b><br>
    PPML · Firth logistic regression<br>
    Spatial validation · TreeSHAP<br>
    Dynamic Time Warping
    </div>
    """,
    unsafe_allow_html=True,
)


if nav == "Overview":

    render_overview()



elif nav == "Enterprise Siting":

    render_enterprise_siting()


elif nav == "R&D Policy Simulator":

    render_policy_simulator()


elif nav == "Decision Analytics":

    page_header(
        "Model evaluation",
        "How should a rare entry event be identified?",
        "High-technology product entry is uncommon in the estimation sample. This section separates official out-of-sample evaluation from exploratory threshold choices, so that model performance is not confused with a user's preferred decision rule.",
    )

    fingerprint = (
        frozen_json.get("artifact_metadata", {}).get("validation_data_sha256", "Not available")
        if isinstance(frozen_json, dict)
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

        available_columns = [
            c for c in columns if c in df_eval.columns
        ]

        show_table(df_eval[available_columns])

    elif frozen_json is not None:

        st.json(frozen_json.get("selected_thresholds", {}))

    else:

        st.warning(
            "The official frozen-threshold evaluation file was not found."
        )

    with st.expander(
        "Methodological audit: test-tuned versus frozen thresholds"
    ):

        st.markdown(
            "This comparison documents the effect of selecting a threshold on the test set versus selecting it from training out-of-fold predictions. The frozen approach is the appropriate result to report as the official holdout evaluation."
        )

        if df_audit is not None:
            show_table(df_audit)
        else:
            st.info(
                "The threshold audit comparison file was not found."
            )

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

        selected_model = st.selectbox(
            "Model",
            list(model_options.keys()),
        )

        selected_col = model_options[selected_model]

        defaults = {
            "B6": 0.1213,
            "B4": 0.0803,
            "B2": 0.0774,
            "B7": 0.1330,
        }

        model_code = selected_model.split("(")[-1].replace(")", "")
        default_tau = defaults.get(model_code, 0.1213)

        tau = st.slider(
            "Operating threshold",
            min_value=0.01,
            max_value=0.35,
            value=default_tau,
            step=0.005,
        )

        cost_ratio = st.slider(
            "Penalty for a missed entry relative to a false alarm",
            min_value=1.0,
            max_value=20.0,
            value=10.0,
            step=1.0,
        )

    if df_preds is None or df_preds.empty:
        logger.error("Decision analytics: prediction dataset (df_preds) is missing or unreadable")
        st.error(
            "Holdout prediction dataset is missing or unreadable."
        )

    elif selected_col not in df_preds.columns:
        logger.warning("Decision analytics: prediction column '%s' not found in dataset", selected_col)
        st.error(
            f"Prediction column not found: {selected_col}"
        )

    elif "actual_entry" not in df_preds.columns:
        logger.error("Decision analytics: ground-truth column 'actual_entry' not found in dataset")
        st.error(
            "Ground-truth column 'actual_entry' not found in prediction dataset."
        )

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

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        f2 = (
            5 * precision * recall / (4 * precision + recall)
            if 4 * precision + recall else 0
        )

        total_cost = fp + cost_ratio * fn

        specificity = (
            tn / (tn + fp)
            if tn + fp else 0
        )

        with col_right:

            result_cols = st.columns(4)

            result_cols[0].metric(
                "Precision",
                f"{precision*100:.1f}%",
            )

            result_cols[1].metric(
                "Recall",
                f"{recall*100:.1f}%",
            )

            result_cols[2].metric(
                "F1 score",
                f"{f1:.3f}",
            )

            result_cols[3].metric(
                "Specificity",
                f"{specificity*100:.1f}%",
            )

            matrix = pd.DataFrame(
                [[tn, fp], [fn, tp]],
                index=[
                    "Observed: no entry",
                    "Observed: entry",
                ],
                columns=[
                    "Predicted: no entry",
                    "Predicted: entry",
                ],
            )

            fig = px.imshow(
                matrix,
                text_auto=True,
                color_continuous_scale=[
                    "#F2F1EB",
                    "#C8D8CF",
                    GREEN,
                ],
                labels={
                    "x": "Model assessment",
                    "y": "Observed outcome",
                    "color": "Count",
                },
                aspect="auto",
            )

            fig.update_layout(
                title="Predictions compared with observed outcomes"
            )

            st.plotly_chart(
                style_figure(fig, 340),
                use_container_width=True,
            )

        st.caption(
            f"Threshold: {tau:.3f} · F2 score: {f2:.3f} · "
            f"Asymmetric cost units: {total_cost:,.0f} · "
            f"True positives: {tp} · False positives: {fp} · "
            f"False negatives: {fn} · True negatives: {tn}"
        )


elif nav == "Innovation Trajectories":

    render_trajectories(df_dist, df_dtw)


st.markdown(
    '<hr class="soft-rule">',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="small-note">Innovation Ecosystem Intelligence · Research analysis platform · Results should be interpreted in the context of the study design and its limitations.</div>',
    unsafe_allow_html=True,
)
