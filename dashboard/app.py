"""Stage 11: Streamlit Security Monitoring Dashboard for the Hybrid NIDS."""

from __future__ import annotations

from pathlib import Path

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


FEATURE_NAMES = load_feature_names()


# -----------------------------------
# API HEALTH CHECK
# -----------------------------------


def check_api() -> dict | None:
    try:
        response = requests.get(f"{API_URL}/health", timeout=15)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


# -----------------------------------
# PREDICTION FUNCTION
# -----------------------------------


def analyze_flows(dataframe: pd.DataFrame) -> pd.DataFrame:
    results: list[dict] = []
    flows = dataframe[FEATURE_NAMES].to_dict(orient="records")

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
# DASHBOARD HEADER
# -----------------------------------

st.title("🛡️ AI-Based Network Intrusion Detection System")
st.caption("Hybrid AI Security Monitoring | Isolation Forest + Random Forest")
st.divider()


# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Module",
    [
        "Security Overview",
        "Traffic Analysis",
        "Security Alerts",
    ],
)


# -----------------------------------
# API STATUS
# -----------------------------------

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

if health["feature_count"] != len(FEATURE_NAMES):
    st.error("Feature schema mismatch between dashboard and API.")
    st.stop()

st.divider()


# -----------------------------------
# INPUT DATA
# -----------------------------------

st.subheader("Network Traffic Input")

input_option = st.radio(
    "Choose traffic source",
    ["Upload CSV", "Demo Dataset"],
    horizontal=True,
)

data: pd.DataFrame | None = None

if input_option == "Upload CSV":
    uploaded_file = st.file_uploader(
        "Upload preprocessed network traffic CSV",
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
            columns=FEATURE_NAMES,
        )

    if "demo_data" in st.session_state:
        data = st.session_state["demo_data"]
        st.info(f"Loaded {len(data)} preprocessed network flows.")


# -----------------------------------
# DATA VALIDATION
# -----------------------------------

if data is not None:
    missing = set(FEATURE_NAMES) - set(data.columns)
    extra = set(data.columns) - set(FEATURE_NAMES)

    if missing or extra:
        st.error(
            f"Feature mismatch. Missing: {len(missing)}, Unexpected: {len(extra)}"
        )
        st.stop()

    data = data[FEATURE_NAMES]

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
                results = analyze_flows(data)
                st.session_state["results"] = results
                st.session_state["input_data"] = data
            st.success("Network traffic analysis completed.")
        except requests.RequestException as exc:
            st.error(f"API request failed: {exc}")


# -----------------------------------
# LOAD RESULTS
# -----------------------------------

if "results" not in st.session_state:
    st.info("Upload a CSV or load the demo dataset to begin analysis.")
    st.stop()

results: pd.DataFrame = st.session_state["results"]


# -----------------------------------
# SECURITY OVERVIEW
# -----------------------------------

if page == "Security Overview":
    st.header("Security Overview")

    total = len(results)
    benign = int((results["final_decision"] == "BENIGN").sum())
    attacks = int(
        results["final_decision"]
        .isin(["KNOWN_ATTACK", "KNOWN_ATTACK_WITH_ANOMALY"])
        .sum()
    )
    suspicious = int((results["final_decision"] == "SUSPICIOUS_UNKNOWN").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Flows", f"{total:,}")
    c2.metric("Benign Traffic", f"{benign:,}")
    c3.metric("Known Attacks", f"{attacks:,}")
    c4.metric("Suspicious Flows", f"{suspicious:,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Traffic Classification")
        fig = px.pie(
            results,
            names="predicted_category",
            title="Predicted Traffic Categories",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Alert Severity")
        severity_counts = results["severity"].value_counts().reset_index()
        severity_counts.columns = ["Severity", "Count"]
        fig = px.bar(
            severity_counts,
            x="Severity",
            y="Count",
            title="Security Severity Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)


# -----------------------------------
# TRAFFIC ANALYSIS
# -----------------------------------

elif page == "Traffic Analysis":
    st.header("Network Traffic Analysis")
    st.subheader("Prediction Results")
    st.dataframe(results, use_container_width=True)

    csv = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Analysis Results",
        data=csv,
        file_name="network_analysis_results.csv",
        mime="text/csv",
    )


# -----------------------------------
# SECURITY ALERTS
# -----------------------------------

elif page == "Security Alerts":
    st.header("Security Alerts")

    alerts = results[results["alert_generated"] == True].copy()  # noqa: E712
    st.metric("Total Generated Alerts", len(alerts))

    if alerts.empty:
        st.success("No alerts generated.")
    else:
        st.dataframe(
            alerts[
                [
                    "predicted_category",
                    "final_decision",
                    "severity",
                    "anomaly_score",
                    "rf_confidence",
                ]
            ],
            use_container_width=True,
        )


st.divider()
st.caption(
    "AI-Based Network Intrusion Detection System | Hybrid ML Monitoring Platform"
)
