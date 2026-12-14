r"""Stage 9: Structured Security Alert Engine for the Hybrid NIDS.

Converts non-BENIGN hybrid detection records into structured, timestamped alert
dictionaries suitable for logging, FastAPI responses (Stage 10), and the
Streamlit SOC dashboard (Stage 11).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Mapping

import pandas as pd


def generate_alert(
    row: Mapping[str, Any],
    telemetry: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Create a structured security alert for any non-BENIGN flow decision.

    Returns ``None`` when ``row["Final_Decision"] == "BENIGN"``.
    Optional network telemetry (IPs, ports, protocol, duration) is attached only
    when explicitly supplied by an authorized live capture / API caller.
    """
    if row["Final_Decision"] == "BENIGN":
        return None

    alert: dict[str, Any] = {
        "alert_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actual_category": (
            str(row["Actual_Category"])
            if "Actual_Category" in row and pd.notna(row["Actual_Category"])
            else None
        ),
        "predicted_category": str(row["Predicted_Category"]),
        "anomaly_score": float(row["Anomaly_Score"]),
        "rf_confidence": float(row["RF_Confidence"]),
        "decision": str(row["Final_Decision"]),
        "severity": str(row["Severity"]),
    }

    if telemetry:
        for key in (
            "source_ip",
            "destination_ip",
            "source_port",
            "destination_port",
            "protocol",
            "flow_duration",
        ):
            if key in telemetry and telemetry[key] is not None:
                alert[key] = telemetry[key]

    return alert


def generate_alerts_from_dataframe(
    results: pd.DataFrame,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Convert non-BENIGN rows of a hybrid NIDS results DataFrame into alert objects."""
    non_benign = results[results["Final_Decision"] != "BENIGN"]
    if limit is not None:
        non_benign = non_benign.head(limit)

    alerts: list[dict[str, Any]] = []
    for record in non_benign.to_dict(orient="records"):
        alert = generate_alert(record)
        if alert is not None:
            alerts.append(alert)
    return alerts
