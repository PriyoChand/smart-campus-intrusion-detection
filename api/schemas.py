from typing import Any
from pydantic import BaseModel, ConfigDict, Field, field_validator

FeatureValue = float | int | str | None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    dataset: str
    model_type: str
    num_features: int
    classes: list[str]
    soc_gate: dict[str, float]


class FlowRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "features": {
                        "http.request.method": "GET",
                        "http.request.version": "HTTP/1.1",
                        "http.content_length": 280.0,
                        "http.request.full_uri": "/login.php?id=1' OR '1'='1",
                        "http.request.uri.query": "id=1' OR '1'='1",
                        "tcp.flags.ack": 1.0,
                        "tcp.dstport": 80,
                    }
                }
            ]
        }
    )

    features: dict[str, FeatureValue] = Field(
        ...,
        description="Network flow attributes (raw or pre-engineered). Omitted inactive fields default to 0 / '0'.",
    )

    @field_validator("features")
    @classmethod
    def check_non_empty(cls, v: dict[str, FeatureValue]) -> dict[str, FeatureValue]:
        if not v:
            raise ValueError("features dictionary must contain at least one field.")
        return v


class BatchFlowRequest(BaseModel):
    flows: list[dict[str, FeatureValue]] = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="List of network flow dictionaries to score in a single vectorized batch.",
    )

    @field_validator("flows")
    @classmethod
    def check_flows_non_empty(
        cls, v: list[dict[str, FeatureValue]]
    ) -> list[dict[str, FeatureValue]]:
        if any(not row for row in v):
            raise ValueError("Each flow dictionary in 'flows' must contain at least one field.")
        return v


class PredictionResponse(BaseModel):
    raw_prediction: str
    soc_verdict: str
    is_attack: bool
    is_unknown_anomaly: bool
    confidence_pct: float
    entropy_bits: float
    probabilities: dict[str, float]
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    total_flows: int
    attacks_detected: int
    unknown_anomalies: int
    normal_flows: int
    total_latency_ms: float
    predictions: list[PredictionResponse]

class FeatureDriftResult(BaseModel):
    feature: str
    psi: float
    ks_statistic: float
    ks_p_value: float
    drift_detected: bool


class DriftResponse(BaseModel):
    status: str
    drift_detected: bool
    total_features_checked: int
    drifted_features_count: int
    drifted_features: list[str]
    feature_reports: list[FeatureDriftResult]