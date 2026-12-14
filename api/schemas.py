from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class Telemetry(BaseModel):
    source_ip: Optional[str] = None
    destination_ip: Optional[str] = None
    source_port: Optional[int] = Field(default=None, ge=0, le=65535)
    destination_port: Optional[int] = Field(default=None, ge=0, le=65535)
    protocol: Optional[str] = None
    flow_duration: Optional[float] = None


class FlowRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, float]
    telemetry: Optional[Telemetry] = None


class BatchFlowRequest(BaseModel):
    flows: list[FlowRequest] = Field(min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    predicted_category: str
    anomaly_score: float
    anomaly_detected: bool
    rf_confidence: float
    final_decision: str
    severity: str
    alert_generated: bool
    alert: Optional[dict] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    feature_count: int


class BatchPredictionResponse(BaseModel):
    total_flows: int
    predictions: list[PredictionResponse]
