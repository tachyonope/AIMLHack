"""Streamlit dashboard for the educational Gear Safety Classifier."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from gear_ml import EDUCATIONAL_NOTICE, load_model, predict_risk
from physics import calculate_physics


REPORTS = ROOT / "reports"
COLORS = {
    "background": "#0B1120",
    "card": "#141E30",
    "input": "#0B1120",
    "primary": "#2563EB",
    "secondary": "#60A5FA",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "border": "#334155",
    "good": "#34D399",
    "risk": "#F87171",
}

st.set_page_config(
    page_title="Gear Safety Classifier",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def read_report_csv(relative_path):
    """Read one committed aggregate report; dashboards do not need workbooks."""
    return pd.read_csv(REPORTS / relative_path)


@st.cache_data(show_spinner=False)
def read_dataset_integrity():
    with (REPORTS / "eda" / "dataset_integrity.json").open(encoding="utf-8") as report_file:
        return json.load(report_file)


@st.cache_resource(show_spinner="Loading the saved model…")
def get_model_bundle():
    """Load the verified artifact once and reuse it for submitted designs."""
    return load_model()


def render_theme():
    st.markdown(
        """
        <style>
        :root {
            --bg: #0B1120;
            --card: #141E30;
            --input: #0B1120;
            --blue: #2563EB;
            --blue-soft: #60A5FA;
            --text: #E2E8F0;
            --muted: #94A3B8;
            --line: #334155;
            --good: #34D399;
            --risk: #F87171;
        }
        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background: var(--bg);
            color: var(--text);
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        [data-testid="stHeader"] { background: var(--bg); }
        [data-testid="stMainBlockContainer"] {
            max-width: 1420px;
            padding-top: 1.7rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3, h4, p, label { color: var(--text); }
        .hero {
            display: flex;
            align-items: center;
            gap: 16px;
            padding: 4px 0 18px;
        }
        .hero-mark {
            width: 48px;
            height: 48px;
            flex: 0 0 48px;
            display: grid;
            place-items: center;
            border: 1px solid #31518e;
            border-radius: 12px;
            background: #111f3a;
        }
        .hero-mark svg { width: 26px; height: 26px; stroke: var(--blue-soft); }
        .hero-kicker {
            color: var(--blue-soft);
            font-size: 0.69rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
            margin-bottom: 3px;
        }
        .hero-title { color: var(--text); font-size: 1.65rem; font-weight: 680; line-height: 1.2; }
        .hero-subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
        .metric-card {
            min-height: 94px;
            padding: 15px 17px;
            border: 1px solid var(--line);
            border-radius: 12px;
            background: var(--card);
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.14);
        }
        .metric-label { color: var(--muted); font-size: 0.73rem; letter-spacing: 0.04em; }
        .metric-value { color: var(--text); font-size: 1.43rem; line-height: 1.3; font-weight: 680; margin-top: 4px; }
        .metric-help { color: var(--muted); font-size: 0.72rem; margin-top: 3px; }
        .section-heading { color: var(--text); font-size: 1.12rem; font-weight: 650; margin: 0 0 3px; }
        .section-copy { color: var(--muted); font-size: 0.84rem; margin: 0 0 14px; }
        .result-card {
            height: 100%;
            padding: 19px 20px;
            border: 1px solid var(--line);
            border-radius: 12px;
            background: var(--card);
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.14);
        }
        .result-source { color: var(--muted); font-size: 0.74rem; letter-spacing: 0.08em; text-transform: uppercase; }
        .result-title { color: var(--text); font-size: 1rem; font-weight: 620; margin-top: 5px; }
        .result-value { color: var(--text); font-size: 1.55rem; line-height: 1.35; font-weight: 700; margin-top: 16px; }
        .result-value.good { color: var(--good); }
        .result-value.risk { color: var(--risk); }
        .result-note { color: var(--muted); font-size: 0.82rem; margin-top: 4px; }
        .agreement-card {
            margin-top: 12px;
            padding: 14px 17px;
            border: 1px solid var(--line);
            border-radius: 12px;
            background: #101a2b;
        }
        .agreement-label { color: var(--muted); font-size: 0.7rem; letter-spacing: 0.1em; text-transform: uppercase; }
        .agreement-text { color: var(--text); font-size: 0.92rem; font-weight: 580; margin-top: 4px; }
        .notice {
            padding: 12px 15px;
            border-left: 3px solid var(--blue-soft);
            border-radius: 0 9px 9px 0;
            background: #101a2b;
            color: var(--muted);
            font-size: 0.82rem;
        }
        .small-label { color: var(--muted); font-size: 0.72rem; font-weight: 650; letter-spacing: 0.04em; }
        .stTabs [data-baseweb="tab-list"] {
            gap: 7px;
            border-bottom: 1px solid var(--line);
            margin-bottom: 18px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 43px;
            padding: 0 15px;
            color: var(--muted);
            border-radius: 9px 9px 0 0;
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            color: var(--text);
            background: var(--card);
        }
        .stTabs [data-baseweb="tab-highlight"] { background: var(--blue); }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--line);
            border-radius: 12px;
            background: var(--card);
        }
        div[data-testid="stNumberInput"] input,
        div[data-testid="stTextInput"] input,
        div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
            background: var(--input);
            color: var(--text);
            border-color: var(--line);
            border-radius: 8px;
        }
        div[data-testid="stNumberInput"] button { background: var(--input); color: var(--muted); }
        div[data-testid="stForm"] { border: 0; padding: 0; }
        div[data-testid="stFormSubmitButton"] button,
        button[kind="primary"], [data-testid="stBaseButton-primary"] {
            min-height: 44px;
            color: #ffffff;
            background: var(--blue);
            border: 1px solid #3b72ee;
            border-radius: 9px;
            font-weight: 650;
        }
        div[data-testid="stFormSubmitButton"] button:hover,
        button[kind="primary"]:hover { background: #1D4ED8; border-color: #60A5FA; }
        [data-testid="stMetric"] {
            padding: 14px 16px;
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 12px;
        }
        [data-testid="stMetricLabel"] { color: var(--muted); }
        [data-testid="stMetricValue"] { color: var(--text); }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--line);
            border-radius: 9px;
            overflow: hidden;
        }
        [data-testid="stExpander"] {
            border: 1px solid var(--line);
            border-radius: 10px;
            background: var(--card);
        }
        [data-testid="stCaptionContainer"] { color: var(--muted); }
        @media (max-width: 700px) {
            [data-testid="stMainBlockContainer"] { padding: 1rem 0.8rem 2rem; }
            .hero-title { font-size: 1.32rem; }
            .hero-subtitle { font-size: 0.82rem; }
            .stTabs [data-baseweb="tab"] { padding: 0 8px; font-size: 0.78rem; }
            .result-card { padding: 16px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def section_title(title, description):
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-copy">{description}</div>', unsafe_allow_html=True)


def metric_card(label, value, help_text):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def report_or_warn(relative_path):
    try:
        return read_report_csv(relative_path)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.warning(f"Report unavailable: {relative_path}. {error}")
        return pd.DataFrame()


GEAR_PRESETS = {
    "Gear A — Safer example": {
        "module_mm": 4.0,
        "teeth": 36,
        "face_width_mm": 30.0,
        "torque_Nm": 60.0,
        "rpm": 1200,
        "tensile_strength_MPa": 700.0,
        "operating_temp_C": 50.0,
    },
    "Gear B — High Risk example": {
        "module_mm": 2.5,
        "teeth": 24,
        "face_width_mm": 20.0,
        "torque_Nm": 150.0,
        "rpm": 2000,
        "tensile_strength_MPa": 500.0,
        "operating_temp_C": 90.0,
    },
}

DEFAULT_GEAR_INPUTS = GEAR_PRESETS["Gear A — Safer example"].copy()


def clear_assessment():
    st.session_state.pop("gear_assessment", None)


def change_gear_preset():
    preset_name = st.session_state["gear_preset"]
    if preset_name in GEAR_PRESETS:
        for name, value in GEAR_PRESETS[preset_name].items():
            st.session_state[f"gear_{name}"] = value
    clear_assessment()


def dark_bar_chart(labels, values, title, value_format="number", color=None):
    color = color or COLORS["secondary"]
    figure, axis = plt.subplots(figsize=(8.2, max(2.7, 0.43 * len(labels) + 0.8)))
    figure.patch.set_facecolor(COLORS["background"])
    axis.set_facecolor(COLORS["card"])
    axis.barh(labels, values, color=color, height=0.62)
    axis.set_title(title, color=COLORS["text"], loc="left", fontsize=12, pad=14, weight="bold")
    axis.tick_params(axis="both", colors=COLORS["muted"], labelsize=9)
    axis.grid(axis="x", color=COLORS["border"], linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color(COLORS["border"])
    if value_format == "percent":
        axis.set_xlim(0, 1)
        axis.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    else:
        axis.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:g}"))
    figure.tight_layout()
    return figure


def dark_line_chart(frame, title):
    figure, axis = plt.subplots(figsize=(8.2, 3.8))
    figure.patch.set_facecolor(COLORS["background"])
    axis.set_facecolor(COLORS["card"])
    series = [
        ("accuracy", "#60A5FA"),
        ("precision", "#34D399"),
        ("recall", "#FBBF24"),
    ]
    for name, color in series:
        axis.plot(frame["threshold"], frame[name], marker="o", linewidth=2, markersize=5, label=name.title(), color=color)
    axis.set_title(title, color=COLORS["text"], loc="left", fontsize=12, pad=14, weight="bold")
    axis.set_xlabel("High Risk cutoff", color=COLORS["muted"])
    axis.set_ylabel("Score", color=COLORS["muted"])
    axis.set_ylim(0, 1.03)
    axis.tick_params(colors=COLORS["muted"], labelsize=9)
    axis.grid(color=COLORS["border"], linewidth=0.7, alpha=0.8)
    axis.legend(frameon=False, labelcolor=COLORS["text"], ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.34))
    for spine in axis.spines.values():
        spine.set_color(COLORS["border"])
    figure.tight_layout()
    return figure


def show_chart(figure):
    st.pyplot(figure, clear_figure=True, width="stretch")
    plt.close(figure)


def render_header(test_metrics, integrity):
    st.markdown(
        """
        <div class="hero">
            <div class="hero-mark" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M10.2 2.7h3.6l.6 2.5a7.4 7.4 0 0 1 1.6.7l2.2-1.2 2.5 2.5-1.2 2.2c.3.5.5 1 .7 1.6l2.5.6v3.6l-2.5.6a7.4 7.4 0 0 1-.7 1.6l1.2 2.2-2.5 2.5-2.2-1.2a7.4 7.4 0 0 1-1.6.7l-.6 2.5h-3.6l-.6-2.5a7.4 7.4 0 0 1-1.6-.7l-2.2 1.2-2.5-2.5 1.2-2.2a7.4 7.4 0 0 1-.7-1.6l-2.5-.6v-3.6l2.5-.6a7.4 7.4 0 0 1 .7-1.6L3.3 7.2l2.5-2.5L8 5.9a7.4 7.4 0 0 1 1.6-.7z" transform="translate(0 -1.4)"/>
                    <circle cx="12" cy="12" r="3.2"/>
                </svg>
            </div>
            <div>
                <div class="hero-kicker">Engineering analytics</div>
                <div class="hero-title">Gear Safety Classifier</div>
                <div class="hero-subtitle">A hybrid physics-based and machine learning gear risk assessment system</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    test = test_metrics.iloc[0] if not test_metrics.empty else None
    training_rows = integrity.get("train", {}).get("rows", "—")
    accuracy = f"{test['accuracy']:.1%}" if test is not None else "—"
    recall = f"{test['recall']:.1%}" if test is not None else "—"
    columns = st.columns(3, gap="medium")
    with columns[0]:
        metric_card("HELD-OUT TEST ACCURACY", accuracy, "Frozen model · 120 test designs")
    with columns[1]:
        metric_card("HIGH RISK RECALL", recall, "Held-out test set · class 1")
    with columns[2]:
        metric_card("TRAINING DESIGNS", f"{training_rows:,}" if isinstance(training_rows, int) else str(training_rows), "Original training workbook · aggregate report")


def render_assessment():
    section_title(
        "Risk assessment",
        "Enter one gear design to compare the simplified physics check with the saved Random Forest model.",
    )
    with st.container(border=True):
        st.markdown("#### Gear inputs")
        st.caption("Use the units shown. The same validated values are passed to both assessment methods.")
        for name, value in DEFAULT_GEAR_INPUTS.items():
            st.session_state.setdefault(f"gear_{name}", value)
        st.session_state.setdefault("gear_preset", "Gear A — Safer example")
        st.radio(
            "Choose a demonstration design or enter custom values",
            ["Gear A — Safer example", "Gear B — High Risk example", "Custom input"],
            horizontal=True,
            key="gear_preset",
            on_change=change_gear_preset,
        )

        first_row = st.columns(4, gap="medium")
        first_row[0].number_input("Module (mm)", min_value=0.001, step=0.1, format="%.2f", key="gear_module_mm", on_change=clear_assessment)
        first_row[1].number_input("Tooth count", min_value=1, step=1, key="gear_teeth", on_change=clear_assessment)
        first_row[2].number_input("Face width (mm)", min_value=0.001, step=0.5, format="%.1f", key="gear_face_width_mm", on_change=clear_assessment)
        first_row[3].number_input("Torque (N·m)", min_value=0.001, step=5.0, format="%.1f", key="gear_torque_Nm", on_change=clear_assessment)

        second_row = st.columns(4, gap="medium")
        second_row[0].number_input("Speed (rpm)", min_value=0, step=100, key="gear_rpm", on_change=clear_assessment)
        second_row[1].number_input("Tensile strength (MPa)", min_value=0.001, step=10.0, format="%.1f", key="gear_tensile_strength_MPa", on_change=clear_assessment)
        second_row[2].number_input("Operating temperature (°C)", min_value=-273.15, step=1.0, format="%.1f", key="gear_operating_temp_C", on_change=clear_assessment)
        second_row[3].markdown('<div class="small-label" style="padding-top: 30px">Assessment domain</div><div style="color:#94A3B8;font-size:.8rem;padding-top:7px">Simplified spur-gear bending check</div>', unsafe_allow_html=True)
        submitted = st.button("Analyse Gear", type="primary", width="stretch")

    if submitted:
        inputs = {
            name: st.session_state[f"gear_{name}"]
            for name in DEFAULT_GEAR_INPUTS
        }
        clear_assessment()
        try:
            physics_result = calculate_physics(**inputs).to_dict()
            ml_result = predict_risk(inputs, get_model_bundle())
            st.session_state["gear_assessment"] = {
                "inputs": inputs,
                "ml": ml_result,
                "physics": physics_result,
            }
        except (ValueError, OverflowError) as error:
            st.error(f"These inputs could not be assessed: {error}")
        except Exception as error:
            st.error(f"The assessment could not be completed: {error}")

    st.markdown(
        f'<div class="notice">{EDUCATIONAL_NOTICE}</div>',
        unsafe_allow_html=True,
    )

    assessment = st.session_state.get("gear_assessment")
    if assessment is None:
        st.info("Enter a design and select Analyse Gear to view both assessments.")
        return

    ml_result = assessment["ml"]
    physics_result = assessment["physics"]
    ml_kind = "risk" if ml_result["predicted_class"] == 1 else "good"
    physics_kind = "risk" if physics_result["physics_class"] == 1 else "good"
    result_columns = st.columns(2, gap="medium")
    with result_columns[0]:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-source">Physics assessment</div>
                <div class="result-title">Simplified bending-stress check</div>
                <div class="result-value {physics_kind}">{physics_result['class_label']}</div>
                <div class="result-note">Safety index: {physics_result['safety_index']:.3f} · Safer at 1.000 or above</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with result_columns[1]:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-source">Machine learning assessment</div>
                <div class="result-title">Random Forest · saved cutoff {ml_result['threshold']:.2f}</div>
                <div class="result-value {ml_kind}">{ml_result['class_label']}</div>
                <div class="result-note">Estimated High Risk label probability: {ml_result['high_risk_probability']:.1%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    agrees = physics_result["physics_class"] == ml_result["predicted_class"]
    if agrees:
        agreement_text = f"Both assessments classify this design as {physics_result['class_label']}. The methods use separate rules and outputs."
    else:
        agreement_text = f"The assessments differ: physics reports {physics_result['class_label']}, while the model reports {ml_result['class_label']}. Review both calculation details."
    st.markdown(
        f'<div class="agreement-card"><div class="agreement-label">Assessment comparison</div><div class="agreement-text">{agreement_text}</div></div>',
        unsafe_allow_html=True,
    )

    detail_columns = st.columns(2, gap="medium")
    with detail_columns[0]:
        with st.expander("Physics calculations and limitations"):
            calculation_fields = [
                "pitch_diameter_mm",
                "tangential_force_N",
                "lewis_form_factor",
                "bending_stress_MPa",
                "allowable_stress_MPa",
                "speed_factor",
                "temperature_factor",
                "effective_stress_MPa",
                "safety_index",
            ]
            details = pd.DataFrame(
                {
                    "Quantity": calculation_fields,
                    "Value": [physics_result[name] for name in calculation_fields],
                }
            )
            st.dataframe(details, hide_index=True, width="stretch")
            for limitation in physics_result["limitations"]:
                st.caption(limitation)
    with detail_columns[1]:
        with st.expander("Model details and input values"):
            st.write(
                {
                    "Model": "Random Forest classifier",
                    "Features": "Seven inputs plus log stress ratio",
                    "High Risk cutoff": ml_result["threshold"],
                    "Input values": assessment["inputs"],
                }
            )
            st.caption("The probability estimates the competition dataset label, not a certified engineering failure probability.")


def render_model_performance(test_metrics):
    section_title(
        "Model performance",
        "Aggregate evaluation results from the frozen model and the original held-out test set.",
    )
    if test_metrics.empty:
        st.warning("The held-out metrics report is unavailable.")
        return
    test = test_metrics.iloc[0]
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("#### Held-out test results")
        metrics_view = pd.DataFrame(
            [
                ("Designs", str(int(test["rows"]))),
                ("Accuracy", f"{test['accuracy']:.1%}"),
                ("High Risk precision", f"{test['precision']:.1%}"),
                ("High Risk recall", f"{test['recall']:.1%}"),
                ("High Risk F1", f"{test['f1']:.3f}"),
                ("Prediction cutoff", f"{test['threshold']:.2f}"),
            ],
            columns=["Measure", "Result"],
        )
        st.dataframe(metrics_view, hide_index=True, width="stretch")
    with right:
        st.markdown("#### Confusion matrix")
        confusion = pd.DataFrame(
            [[int(test["true_negatives"]), int(test["false_positives"])],
             [int(test["false_negatives"]), int(test["true_positives"])]],
            index=["Actual Safer", "Actual High Risk"],
            columns=["Predicted Safer", "Predicted High Risk"],
        )
        st.dataframe(confusion, width="stretch")
        st.caption("Rows are actual classes; columns are predicted classes.")

    comparison = report_or_warn("model_comparison/model_comparison.csv")
    threshold_report = report_or_warn("threshold_comparison/threshold_comparison.csv")
    feature_report = report_or_warn("final_evaluation/feature_importance.csv")

    if not comparison.empty:
        st.markdown("#### Cross-validation model comparison")
        st.caption("Identical stratified five-fold training splits. The held-out test set is not used in this comparison.")
        ordered = comparison.sort_values("mean_accuracy")
        figure = dark_bar_chart(
            ordered["model"] + " · " + ordered["feature_set"],
            ordered["mean_accuracy"],
            "Mean validation accuracy",
            value_format="percent",
            color=COLORS["secondary"],
        )
        show_chart(figure)
        st.dataframe(comparison, hide_index=True, width="stretch")

    if not threshold_report.empty:
        st.markdown("#### Training-fold cutoff comparison")
        st.caption("Out-of-fold probabilities on training designs. A High Risk prediction is made when probability is at least the cutoff.")
        figure = dark_line_chart(threshold_report.sort_values("threshold"), "Threshold metrics on training folds")
        show_chart(figure)
        st.dataframe(threshold_report, hide_index=True, width="stretch")

    if not feature_report.empty:
        st.markdown("#### Random Forest feature importance")
        st.caption("Relative model importance; correlated inputs may share importance. These values do not show causation.")
        ordered = feature_report.sort_values("importance")
        figure = dark_bar_chart(
            ordered["feature"],
            ordered["importance"],
            "Feature importance",
            value_format="percent",
            color=COLORS["primary"],
        )
        show_chart(figure)
        st.dataframe(feature_report, hide_index=True, width="stretch")


def render_dataset_insights():
    section_title(
        "Dataset insights",
        "Training-set summaries from the committed aggregate EDA reports; workbook files are not needed to view these results.",
    )
    try:
        integrity = read_dataset_integrity()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        integrity = {}
        st.warning(f"Dataset integrity report unavailable: {error}")

    distribution = report_or_warn("eda/training_class_distribution.csv")
    candidates = report_or_warn("eda/training_feature_candidates.csv")
    summary = report_or_warn("eda/training_feature_summary.csv")
    if not distribution.empty:
        high_risk_count = int(distribution.loc[distribution["high_risk"] == 1, "count"].iloc[0])
        safer_count = int(distribution.loc[distribution["high_risk"] == 0, "count"].iloc[0])
        class_columns = st.columns(2, gap="medium")
        with class_columns[0]:
            metric_card("SAFER TRAINING DESIGNS", f"{safer_count}", "Class 0 · original labels")
        with class_columns[1]:
            metric_card("HIGH RISK TRAINING DESIGNS", f"{high_risk_count}", "Class 1 · original labels")
        figure = dark_bar_chart(
            distribution["class_name"],
            distribution["count"],
            "Training label distribution",
            color=COLORS["secondary"],
        )
        show_chart(figure)

    if not candidates.empty:
        raw_features = candidates[candidates["feature"].isin([
            "module_mm", "teeth", "face_width_mm", "torque_Nm", "rpm", "tensile_strength_MPa", "operating_temp_C"
        ])].copy()
        raw_features = raw_features.sort_values("pearson_with_high_risk")
        figure = dark_bar_chart(
            raw_features["feature"],
            raw_features["pearson_with_high_risk"],
            "Pearson correlation with the High Risk label",
            color=COLORS["secondary"],
        )
        show_chart(figure)
        st.caption("Correlation describes association in the training data; it does not establish causation.")

    if not summary.empty:
        raw_names = ["module_mm", "teeth", "face_width_mm", "torque_Nm", "rpm", "tensile_strength_MPa", "operating_temp_C"]
        raw_summary = summary[summary["feature"].isin(raw_names)].copy()
        display_columns = [column for column in ["feature", "unit", "mean", "std", "min", "25%", "50%", "75%", "max"] if column in raw_summary]
        st.markdown("#### Training input summary")
        st.dataframe(raw_summary[display_columns], hide_index=True, width="stretch")

    if integrity:
        st.markdown("#### Workbook integrity summary")
        train = integrity.get("train", {})
        test = integrity.get("test", {})
        missing_train = sum(train.get("missing_values", {}).values())
        missing_test = sum(test.get("missing_values", {}).values())
        dup_train = train.get("duplicate_rows_beyond_first", "—")
        dup_test = test.get("duplicate_rows_beyond_first", "—")
        audit = pd.DataFrame(
            [
                ("Rows", train.get("rows", "—"), test.get("rows", "—")),
                ("Missing cells", missing_train, missing_test),
                ("Duplicate rows beyond first", dup_train, dup_test),
            ],
            columns=["Audit", "Training set", "Held-out test set"],
        )
        st.dataframe(audit, hide_index=True, width="stretch")


def render_methodology():
    section_title(
        "Methodology",
        "Two independent educational assessments use the same seven input values and produce separate outputs.",
    )
    st.markdown(
        f'<div class="notice">{EDUCATIONAL_NOTICE}</div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("#### Physics assessment")
            st.write("A simplified spur-gear tooth-bending calculation based on the competition brief.")
            st.code(
                "d = module × teeth\n"
                "Wt = 2 × torque_Nm × 1000 / d\n"
                "Y = 0.154 − 0.912 / teeth\n"
                "σb = Wt / (face_width × module × Y)\n"
                "fs = 1 + 0.00005 × (rpm − 500)\n"
                "ft = 1 + 0.0015 × max(temp_C − 40, 0)\n"
                "σeff = σb × fs × ft\n"
                "Safety index = (tensile strength / 2.5) / σeff\n"
                "Safer when safety index ≥ 1",
                language="text",
            )
            st.write("The calculation excludes wear, pitting, detailed dynamic loads, and full AGMA/ISO corrections.")
    with right:
        with st.container(border=True):
            st.markdown("#### Machine learning assessment")
            st.write("A saved Random Forest estimates the original competition dataset’s High Risk label.")
            st.markdown(
                """
                - 100 trees; `random_state=42`
                - Seven raw gear inputs plus the internally calculated log stress ratio
                - Class 1 is High Risk; class 0 is Safer
                - Saved cutoff: **0.30**, inclusive
                - Test evaluation: 120 held-out designs, used after model choices were fixed
                """
            )
            st.write("The displayed probability is an estimate for the competition label, not an engineering failure probability.")

    st.markdown("#### Shared input contract")
    st.dataframe(
        pd.DataFrame(
            [
                ("module_mm", "mm"),
                ("teeth", "whole count; at least 6 for a positive Lewis factor"),
                ("face_width_mm", "mm"),
                ("torque_Nm", "N·m; positive magnitude"),
                ("rpm", "rev/min; zero or greater"),
                ("tensile_strength_MPa", "MPa; positive"),
                ("operating_temp_C", "°C; at or above −273.15"),
            ],
            columns=["Input", "Required value"],
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown("#### Data and model limits")
    st.write(
        "The physics formulas and ML model are independent. The specifications report 26 of 480 training labels and 7 of 120 test labels disagreeing with the fixed physics equations. The disagreement cause is unverified; labels and formulas are not changed here."
    )
    st.write(
        "Observed workbook ranges are not certified operating limits. Real gear design requires qualified engineering review and applicable design standards."
    )


def main():
    render_theme()
    try:
        test_metrics = read_report_csv("final_evaluation/test_metrics.csv")
        integrity = read_dataset_integrity()
    except (OSError, ValueError, pd.errors.ParserError, json.JSONDecodeError) as error:
        st.error(f"A committed aggregate report could not be loaded: {error}")
        test_metrics = pd.DataFrame()
        integrity = {}

    render_header(test_metrics, integrity)
    tabs = st.tabs(["Risk Assessment", "Model Performance", "Dataset Insights", "Methodology"])
    with tabs[0]:
        render_assessment()
    with tabs[1]:
        render_model_performance(test_metrics)
    with tabs[2]:
        render_dataset_insights()
    with tabs[3]:
        render_methodology()


if __name__ == "__main__":
    main()
