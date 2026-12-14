"""Stage 11: Streamlit Security Monitoring Dashboard for the Hybrid NIDS."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# -----------------------------------
# CONFIGURATION
# -----------------------------------

ROOT = Path(__file__).resolve().parent.parent

API_URL = "http://127.0.0.1:8001"

FEATURE_PATH = ROOT / "models" / "selected_features.pkl"

X_TEST_PATH = ROOT / "data" / "processed" / "X_test.npy"


def configure_page() -> None:
    st.set_page_config(
        page_title="AI Network Security Monitor",
        page_icon="🛡️",
        layout="wide",
    )


# -----------------------------------
# LOAD FEATURE NAMES
# -----------------------------------


@st.cache_resource
def load_feature_names() -> list[str]:
    return [str(name) for name in joblib.load(FEATURE_PATH)]


# -----------------------------------
# DATA & ALERT HELPERS (TESTABLE)
# -----------------------------------


def format_readable_results(results: pd.DataFrame) -> pd.DataFrame:
    """Flatten nested `alert` dicts into readable scalar columns for UI tables."""
    df = results.copy()
    if "alert" in df.columns:
        alerts_series = df["alert"].apply(
            lambda item: item if isinstance(item, dict) else {}
        )
        df["alert_id"] = alerts_series.apply(lambda d: d.get("alert_id"))
        df["alert_timestamp"] = alerts_series.apply(lambda d: d.get("timestamp"))
        df["source_ip"] = alerts_series.apply(lambda d: d.get("source_ip"))
        df["destination_ip"] = alerts_series.apply(lambda d: d.get("destination_ip"))
        df["protocol"] = alerts_series.apply(lambda d: d.get("protocol"))
        df = df.drop(columns=["alert"])
    return df


def filter_results(
    df: pd.DataFrame,
    categories: list[str] | None = None,
    severities: list[str] | None = None,
) -> pd.DataFrame:
    """Filter prediction/alert DataFrame by predicted category and severity."""
    filtered = df
    if categories:
        filtered = filtered[filtered["predicted_category"].isin(categories)]
    if severities:
        filtered = filtered[filtered["severity"].isin(severities)]
    return filtered


# -----------------------------------
# API HEALTH CHECK
# -----------------------------------


def check_api() -> dict[str, Any] | None:
    try:
        response = requests.get(f"{API_URL}/health", timeout=15)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


# -----------------------------------
# PREDICTION FUNCTION
# -----------------------------------


def analyze_flows(dataframe: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    results: list[dict[str, Any]] = []
    flows = dataframe[feature_names].to_dict(orient="records")

    progress = st.progress(0)
    status = st.empty()
    total = len(flows)

    # API accepts maximum 100 flows per batch.
    for start in range(0, total, 100):
        batch = flows[start : start + 100]

        status.write(
            f"Analyzing flows {start + 1} to {start + len(batch)} of {total}"
        )

        response = requests.post(
            f"{API_URL}/predict/batch",
            json={"flows": [{"features": flow} for flow in batch]},
            timeout=180,
        )
        response.raise_for_status()
        results.extend(response.json()["predictions"])
        progress.progress(min((start + len(batch)) / total, 1.0))

    status.success("Analysis completed!")
    return pd.DataFrame(results)


# -----------------------------------
# STREAMLIT APPLICATION
# -----------------------------------


def main() -> None:
    configure_page()
    feature_names = load_feature_names()

    # Header
    st.title("🛡️ AI-Based Network Intrusion Detection System")
    st.caption(
        "Hybrid AI Security Monitoring | Isolation Forest + Random Forest "
        "(Model Predictions — Demonstration Mode on Preprocessed Flows)"
    )
    st.divider()

    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Module",
        [
            "Security Overview",
            "Traffic Analysis",
            "Security Alerts",
        ],
    )

    # API Status
    health = check_api()
    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("System Status")
    with col2:
        if health:
            st.success("API Connected")
        else:
            st.error("API Disconnected")

    if not health:
        st.warning("Start the FastAPI server before analyzing traffic.")
        st.code("uvicorn api.main:app --host 127.0.0.1 --port 8001")
        st.stop()

    if health["feature_count"] != len(feature_names):
        st.error("Feature schema mismatch between dashboard and API.")
        st.stop()

    st.divider()

    # Input Data
    st.subheader("Network Traffic Input")
    st.info(
        "**Input Format Notice:** Upload accepts **only preprocessed 45-feature, "
        "RobustScaler-transformed CSVs** matching `models/selected_features.pkl` "
        "(raw 78/81-column CIC-IDS2017 CSVs must be passed through the Stage 4 pipeline first). "
        "Demo Mode replays historical CIC-IDS2017 test flows (not live network capture)."
    )

    input_option = st.radio(
        "Choose traffic source",
        ["Upload Preprocessed CSV (45 Features)", "Demo Dataset (CIC-IDS2017 Sample)"],
        horizontal=True,
    )

    data: pd.DataFrame | None = None

    if input_option.startswith("Upload"):
        uploaded_file = st.file_uploader(
            "Upload preprocessed 45-feature network traffic CSV",
            type=["csv"],
        )
        if uploaded_file is not None:
            data = pd.read_csv(uploaded_file)
    else:
        if st.button("Load CIC-IDS2017 Demo Data"):
            X_test = np.load(X_TEST_PATH)
            sample_size = min(500, len(X_test))
            st.session_state["demo_data"] = pd.DataFrame(
                X_test[:sample_size],
                columns=feature_names,
            )

        if "demo_data" in st.session_state:
            data = st.session_state["demo_data"]
            st.info(f"Loaded {len(data):,} preprocessed CIC-IDS2017 test flows.")

    # Data Validation & Execution
    if data is not None:
        missing = sorted(set(feature_names) - set(data.columns))
        extra = sorted(set(data.columns) - set(feature_names))

        if missing or extra:
            st.error(
                f"Feature mismatch: expected {len(feature_names)} preprocessed features. "
                f"Missing: {len(missing)}, Unexpected: {len(extra)}. "
                "If you uploaded a raw 81-column CIC-IDS2017 CSV, please run Stage 4 preprocessing first."
            )
            with st.expander("View Schema Mismatch Details"):
                if missing:
                    st.write("**Missing expected features (sample):**", missing[:10])
                if extra:
                    st.write("**Unexpected columns found (sample):**", extra[:10])
            st.stop()

        data = data[feature_names]

        if data.empty:
            st.error("Uploaded dataset is empty.")
            st.stop()

        data = data.apply(pd.to_numeric, errors="coerce")

        if not np.isfinite(data.to_numpy(dtype=float)).all():
            st.error("Dataset contains missing or non-finite feature values.")
            st.stop()

        if st.button("Analyze Network Traffic", type="primary"):
            try:
                with st.spinner("Analyzing network traffic..."):
                    raw_results = analyze_flows(data, feature_names)
                    st.session_state["raw_results"] = raw_results
                    st.session_state["results"] = format_readable_results(raw_results)
                    st.session_state["input_data"] = data
                    st.session_state["analysis_timestamp"] = (
                        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                    )
                st.success("Network traffic analysis completed.")
            except requests.RequestException as exc:
                st.error(f"API request failed: {exc}")

    if "results" not in st.session_state:
        st.info("Upload a preprocessed 45-feature CSV or load the demo dataset to begin analysis.")
        st.stop()

    results: pd.DataFrame = st.session_state["results"]
    raw_results: pd.DataFrame = st.session_state["raw_results"]
    analysis_ts: str = st.session_state.get("analysis_timestamp", "Unknown")

    # Persistent Run Summary Banner (Requirement 5 & 6)
    st.caption(
        f"**Last Analysis Run:** `{len(results):,}` flows analyzed at `{analysis_ts}` | "
        "Note: All categories and scores below are **model predictions**, not ground-truth labels."
    )

    # Sidebar Filters (Requirement 2)
    st.sidebar.divider()
    st.sidebar.subheader("Filters")
    all_categories = sorted(results["predicted_category"].unique().tolist())
    all_severities = [
        sev
        for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW")
        if sev in set(results["severity"].unique())
    ]

    selected_categories = st.sidebar.multiselect(
        "Predicted Attack Category",
        options=all_categories,
        default=all_categories,
    )
    selected_severities = st.sidebar.multiselect(
        "Alert Severity",
        options=all_severities,
        default=all_severities,
    )

    filtered_results = filter_results(
        results,
        categories=selected_categories,
        severities=selected_severities,
    )

    # -----------------------------------
    # SECURITY OVERVIEW
    # -----------------------------------
    if page == "Security Overview":
        st.header("Security Overview (Model Predictions)")

        total = len(filtered_results)
        benign = int((filtered_results["final_decision"] == "BENIGN").sum())
        attacks = int(
            filtered_results["final_decision"]
            .isin(["KNOWN_ATTACK", "KNOWN_ATTACK_WITH_ANOMALY"])
            .sum()
        )
        suspicious = int(
            (filtered_results["final_decision"] == "SUSPICIOUS_UNKNOWN").sum()
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Flows Shown / Analyzed", f"{total:,} / {len(results):,}")
        c2.metric("Predicted Benign", f"{benign:,}")
        c3.metric("Predicted Known Attacks", f"{attacks:,}")
        c4.metric("Suspicious Unknowns", f"{suspicious:,}")

        st.divider()

        left, right = st.columns(2)
        with left:
            st.subheader("Predicted Traffic Classification")
            fig = px.pie(
                filtered_results,
                names="predicted_category",
                title="Model-Predicted Traffic Categories",
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.subheader("Predicted Alert Severity")
            severity_counts = filtered_results["severity"].value_counts().reset_index()
            severity_counts.columns = ["Severity", "Count"]
            fig = px.bar(
                severity_counts,
                x="Severity",
                y="Count",
                color="Severity",
                color_discrete_map={
                    "CRITICAL": "#e74c3c",
                    "HIGH": "#e67e22",
                    "MEDIUM": "#f1c40f",
                    "LOW": "#2ecc71",
                },
                title="Security Severity Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

        # Requirement 3: Anomaly Score Distribution Charts
        st.divider()
        st.subheader("Isolation Forest Anomaly Score Distribution")
        score_left, score_right = st.columns(2)
        with score_left:
            fig_hist = px.histogram(
                filtered_results,
                x="anomaly_score",
                color="final_decision",
                nbins=40,
                barmode="overlay",
                opacity=0.75,
                title="Anomaly Score Histogram by Hybrid Decision",
                labels={"anomaly_score": "Anomaly Score (Higher = More Unusual)"},
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with score_right:
            fig_box = px.box(
                filtered_results,
                x="predicted_category",
                y="anomaly_score",
                color="severity",
                title="Anomaly Score Spread by Predicted Category",
                labels={
                    "predicted_category": "Predicted Category",
                    "anomaly_score": "Anomaly Score",
                },
            )
            st.plotly_chart(fig_box, use_container_width=True)

    # -----------------------------------
    # TRAFFIC ANALYSIS
    # -----------------------------------
    elif page == "Traffic Analysis":
        st.header("Network Traffic Analysis (Model Predictions)")
        st.write(
            f"Showing **{len(filtered_results):,}** of **{len(results):,}** analyzed flows."
        )

        display_cols = [
            col
            for col in (
                "predicted_category",
                "final_decision",
                "severity",
                "anomaly_detected",
                "anomaly_score",
                "rf_confidence",
                "alert_generated",
                "alert_id",
            )
            if col in filtered_results.columns
        ]
        st.dataframe(filtered_results[display_cols], use_container_width=True)

        csv = filtered_results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Analysis Results",
            data=csv,
            file_name="network_analysis_results.csv",
            mime="text/csv",
        )

    # -----------------------------------
    # SECURITY ALERTS
    # -----------------------------------
    elif page == "Security Alerts":
        st.header("Security Alerts")

        alerts = filtered_results[filtered_results["alert_generated"] == True].copy()  # noqa: E712
        st.metric("Filtered Alerts", f"{len(alerts):,}")

        if alerts.empty:
            st.success("No alerts match the current filter selection.")
        else:
            # Requirement 1: Clean readable alert table (no nested JSON column)
            alert_cols = [
                col
                for col in (
                    "alert_id",
                    "alert_timestamp",
                    "predicted_category",
                    "final_decision",
                    "severity",
                    "anomaly_score",
                    "rf_confidence",
                )
                if col in alerts.columns
            ]
            st.dataframe(alerts[alert_cols], use_container_width=True)

            # Requirement 4: Separate Alert-Detail Panel
            st.divider()
            st.subheader("Alert Detail Inspector")
            alert_indices = alerts.index.tolist()
            selected_idx = st.selectbox(
                "Select an alert row to inspect full details",
                options=alert_indices,
                format_func=lambda idx: (
                    f"Flow #{idx} | {alerts.loc[idx, 'severity']} | "
                    f"{alerts.loc[idx, 'predicted_category']} | "
                    f"Score: {alerts.loc[idx, 'anomaly_score']:.4f}"
                ),
            )

            selected_row = alerts.loc[selected_idx]
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Predicted Category", str(selected_row["predicted_category"]))
            d2.metric("Severity", str(selected_row["severity"]))
            d3.metric("Anomaly Score", f"{selected_row['anomaly_score']:.5f}")
            d4.metric("RF Confidence", f"{selected_row['rf_confidence']:.4f}")

            st.write(f"**Hybrid Decision:** `{selected_row['final_decision']}`")
            if pd.notna(selected_row.get("alert_id")):
                st.write(f"**Alert ID:** `{selected_row['alert_id']}`")
            if pd.notna(selected_row.get("alert_timestamp")):
                st.write(f"**Alert Timestamp:** `{selected_row['alert_timestamp']}`")

            raw_alert_obj = raw_results.loc[selected_idx].get("alert")
            if isinstance(raw_alert_obj, dict):
                with st.expander("View Raw Structured Alert Payload"):
                    st.json(raw_alert_obj)

    st.divider()
    st.caption(
        "AI-Based Network Intrusion Detection System | Hybrid ML Monitoring Platform"
    )


if __name__ == "__main__":
    main()
