from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException

from api.dependencies import get_engine
from api.schemas import (
    BatchFlowRequest,
    BatchPredictionResponse,
    FlowRequest,
    HealthResponse,
    PredictionResponse,
)
from src.alert_engine import generate_alert
from src.hybrid_nids import HybridNIDSEngine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload models at startup so the first /health check responds immediately.
    get_engine()
    yield


app = FastAPI(
    title="AI-Based Network Intrusion Detection System",
    description=(
        "Hybrid Network Intrusion Detection API using "
        "Isolation Forest and Random Forest."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "AI-Based Network Intrusion Detection API",
        "status": "running",
        "documentation": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    try:
        engine = get_engine()
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            feature_count=len(engine.feature_names),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model initialization failed: {str(exc)}",
        )


def prepare_features(flow: FlowRequest, engine: HybridNIDSEngine) -> np.ndarray:
    expected = list(engine.feature_names)
    received = flow.features

    missing = set(expected) - set(received)
    extra = set(received) - set(expected)

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Feature schema mismatch",
                "missing_features": sorted(missing),
                "unexpected_features": sorted(extra),
            },
        )

    try:
        values = [float(received[name]) for name in expected]
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="All features must be numeric.",
        )

    X = np.asarray(values, dtype=np.float64)

    if not np.isfinite(X).all():
        raise HTTPException(
            status_code=422,
            detail="Feature values must be finite.",
        )

    return X


def run_predictions(flows: list[FlowRequest]) -> list[PredictionResponse]:
    engine = get_engine()

    # Validate and stack all flows into a single (n, 45) matrix before inference.
    X = np.vstack([prepare_features(flow, engine) for flow in flows])

    try:
        # Single vectorized model invocation for the entire batch.
        results = engine.predict_dataframe(X)

        predictions: list[PredictionResponse] = []
        for index, (_, row) in enumerate(results.iterrows()):
            telemetry = (
                flows[index].telemetry.model_dump(exclude_none=True)
                if flows[index].telemetry
                else None
            )
            alert = generate_alert(row.to_dict(), telemetry=telemetry)

            predictions.append(
                PredictionResponse(
                    predicted_category=str(row["Predicted_Category"]),
                    anomaly_score=float(row["Anomaly_Score"]),
                    anomaly_detected=bool(row["Anomaly_Detected"]),
                    rf_confidence=float(row["RF_Confidence"]),
                    final_decision=str(row["Final_Decision"]),
                    severity=str(row["Severity"]),
                    alert_generated=alert is not None,
                    alert=alert,
                )
            )

        return predictions
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(exc)}",
        )


@app.post("/predict", response_model=PredictionResponse)
def predict_flow(flow: FlowRequest) -> PredictionResponse:
    predictions = run_predictions([flow])
    return predictions[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchFlowRequest) -> BatchPredictionResponse:
    predictions = run_predictions(request.flows)
    return BatchPredictionResponse(
        total_flows=len(predictions),
        predictions=predictions,
    )
