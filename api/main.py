import os
import time
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from api.schemas import (
    BatchFlowRequest,
    BatchPredictionResponse,
    DriftResponse,
    FlowRequest,
    HealthResponse,
    PredictionResponse,
)
from src.config import load_config, resolve_path
from src.drift import detect_drift
from src.features import engineer_features
from src.packet_parser import parse_pcap_bytes

# --- Prometheus Telemetry ---
REQUEST_COUNT = Counter(
    "ids_requests_total",
    "Total inference requests received by the IDS API",
    ["endpoint", "status"],
)
FLOWS_PROCESSED = Counter(
    "ids_flows_processed_total",
    "Total network flows classified by SOC verdict type",
    ["verdict_type"],
)
ATTACK_CLASS_COUNT = Counter(
    "ids_attack_class_total",
    "Detected flows broken down by predicted class",
    ["attack_class"],
)
INFERENCE_LATENCY = Histogram(
    "ids_inference_latency_seconds",
    "End-to-end feature engineering + model inference latency",
    ["endpoint"],
)

# --- Application State (loaded once at startup) ---
state: dict[str, Any] = {
    "cfg": None,
    "pipeline": None,
    "label_encoder": None,
    "num_cols": [],
    "cat_cols": [],
    "reference_df": None,
}


def _extract_expected_columns(pipeline) -> tuple[list[str], list[str]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for name, _, cols in preprocessor.transformers_:
        if name == "num":
            num_cols = list(cols)
        elif name == "cat":
            cat_cols = list(cols)
    return num_cols, cat_cols


@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = os.getenv("IDS_CONFIG_PATH", "configs/edge_iiot.yaml")
    cfg = load_config(config_path)

    pipeline_path = resolve_path(cfg["artifacts"]["pipeline_path"])
    encoder_path = resolve_path(cfg["artifacts"]["encoder_path"])

    pipeline = joblib.load(pipeline_path)
    label_encoder = joblib.load(encoder_path)
    num_cols, cat_cols = _extract_expected_columns(pipeline)

    state["cfg"] = cfg
    state["pipeline"] = pipeline
    state["label_encoder"] = label_encoder
    state["num_cols"] = num_cols
    state["cat_cols"] = cat_cols

    processed_path = resolve_path(cfg["data"]["processed_path"])
    if processed_path.exists():
        ref_df = pd.read_parquet(processed_path, columns=num_cols)
        state["reference_df"] = (
            ref_df.sample(n=min(20000, len(ref_df)), random_state=42)
            if len(ref_df) > 20000
            else ref_df
        )
    else:
        state["reference_df"] = None

    yield
    state.clear()


app = FastAPI(
    title="Smart Campus IDS Inference API",
    description="Production intrusion detection microservice with shared feature engineering, SOC Confidence/Entropy Gate, and Prometheus metrics.",
    version="1.0.0",
    lifespan=lifespan,
)


def _prepare_dataframe(flows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(flows)
    df = engineer_features(df, state["cfg"])

    num_cols = state["num_cols"]
    cat_cols = state["cat_cols"]

    # Fill any omitted inactive protocol columns with safe defaults
    missing_num = {c: 0.0 for c in num_cols if c not in df.columns}
    missing_cat = {c: "0" for c in cat_cols if c not in df.columns}
    if missing_num or missing_cat:
        defaults = pd.DataFrame({**missing_num, **missing_cat}, index=df.index)
        df = pd.concat([df, defaults], axis=1)

    return df[num_cols + cat_cols]


def _score_flows(flows: list[dict[str, Any]], endpoint: str) -> tuple[list[PredictionResponse], float]:
    if state["pipeline"] is None:
        raise HTTPException(status_code=503, detail="Model pipeline is not loaded.")

    t0 = time.perf_counter()
    X = _prepare_dataframe(flows)

    pipeline = state["pipeline"]
    le = state["label_encoder"]
    cfg = state["cfg"]

    probs = pipeline.predict_proba(X)
    pred_ids = np.argmax(probs, axis=1)
    pred_labels = le.inverse_transform(pred_ids)
    confidences = np.max(probs, axis=1) * 100.0
    entropies = -(probs * np.log2(probs + 1e-12)).sum(axis=1)

    elapsed_sec = time.perf_counter() - t0
    INFERENCE_LATENCY.labels(endpoint=endpoint).observe(elapsed_sec)
    total_ms = round(elapsed_sec * 1000.0, 3)
    per_flow_ms = round(total_ms / len(flows), 3)

    soc_cfg = cfg.get("soc_gate", {})
    min_conf = float(soc_cfg.get("min_confidence_pct", 50.0))
    max_ent = float(soc_cfg.get("max_entropy_bits", 2.5))
    normal_class = cfg["features"].get("normal_class", "Normal")
    class_names = le.classes_.tolist()

    results: list[PredictionResponse] = []
    for i, (label, conf, ent) in enumerate(zip(pred_labels, confidences, entropies)):
        conf_val = round(float(conf), 2)
        ent_val = round(float(ent), 3)
        is_unknown = bool(conf_val < min_conf or ent_val > max_ent)

        if is_unknown:
            verdict = "Unknown Anomaly"
            is_attack = True
            FLOWS_PROCESSED.labels(verdict_type="unknown_anomaly").inc()
            ATTACK_CLASS_COUNT.labels(attack_class="Unknown Anomaly").inc()
        elif label == normal_class:
            verdict = normal_class
            is_attack = False
            FLOWS_PROCESSED.labels(verdict_type="normal").inc()
            ATTACK_CLASS_COUNT.labels(attack_class=normal_class).inc()
        else:
            verdict = f"Attack ({label})"
            is_attack = True
            FLOWS_PROCESSED.labels(verdict_type="attack").inc()
            ATTACK_CLASS_COUNT.labels(attack_class=str(label)).inc()

        prob_map = {
            cls: round(float(p), 4) for cls, p in zip(class_names, probs[i])
        }

        results.append(
            PredictionResponse(
                raw_prediction=str(label),
                soc_verdict=verdict,
                is_attack=is_attack,
                is_unknown_anomaly=is_unknown,
                confidence_pct=conf_val,
                entropy_bits=ent_val,
                probabilities=prob_map,
                latency_ms=per_flow_ms,
            )
        )

    return results, total_ms


@app.get("/", tags=["System"])
async def root() -> dict[str, str]:
    return {"service": "Smart Campus IDS API", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    if state["pipeline"] is None or state["cfg"] is None:
        raise HTTPException(status_code=503, detail="Model not ready.")

    cfg = state["cfg"]
    return HealthResponse(
        status="ok",
        model_loaded=True,
        dataset=cfg["dataset_name"],
        model_type=cfg["model"]["champion"],
        num_features=len(state["num_cols"]) + len(state["cat_cols"]),
        classes=state["label_encoder"].classes_.tolist(),
        soc_gate=cfg.get("soc_gate", {}),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict_single(request: FlowRequest) -> PredictionResponse:
    try:
        preds, _ = _score_flows([request.features], endpoint="/predict")
        REQUEST_COUNT.labels(endpoint="/predict", status="200").inc()
        return preds[0]
    except HTTPException:
        REQUEST_COUNT.labels(endpoint="/predict", status="503").inc()
        raise
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/predict", status="500").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict-batch", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch(request: BatchFlowRequest) -> BatchPredictionResponse:
    try:
        preds, total_ms = _score_flows(request.flows, endpoint="/predict-batch")
        REQUEST_COUNT.labels(endpoint="/predict-batch", status="200").inc()

        unknown_count = sum(1 for p in preds if p.is_unknown_anomaly)
        normal_count = sum(1 for p in preds if not p.is_attack)
        attack_count = len(preds) - normal_count

        return BatchPredictionResponse(
            total_flows=len(preds),
            attacks_detected=attack_count,
            unknown_anomalies=unknown_count,
            normal_flows=normal_count,
            total_latency_ms=total_ms,
            predictions=preds,
        )
    except HTTPException:
        REQUEST_COUNT.labels(endpoint="/predict-batch", status="503").inc()
        raise
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/predict-batch", status="500").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict-pcap", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_pcap(file: UploadFile = File(...)) -> BatchPredictionResponse:
    if not file.filename or not file.filename.lower().endswith((".pcap", ".pcapng")):
        raise HTTPException(status_code=400, detail="Only .pcap or .pcapng files are supported.")
    try:
        raw_bytes = await file.read()
        flows = parse_pcap_bytes(raw_bytes)
        if not flows:
            raise HTTPException(status_code=400, detail="No packets found in uploaded PCAP file.")

        preds, total_ms = _score_flows(flows, endpoint="/predict-pcap")
        REQUEST_COUNT.labels(endpoint="/predict-pcap", status="200").inc()

        unknown_count = sum(1 for p in preds if p.is_unknown_anomaly)
        normal_count = sum(1 for p in preds if not p.is_attack)
        return BatchPredictionResponse(
            total_flows=len(preds),
            attacks_detected=len(preds) - normal_count,
            unknown_anomalies=unknown_count,
            normal_flows=normal_count,
            total_latency_ms=total_ms,
            predictions=preds,
        )
    except HTTPException:
        raise
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/predict-pcap", status="500").inc()
        raise HTTPException(status_code=500, detail=f"PCAP parsing failed: {exc}") from exc


@app.post("/drift", response_model=DriftResponse, tags=["Observability"])
async def check_drift(request: BatchFlowRequest) -> DriftResponse:
    if state.get("reference_df") is None:
        raise HTTPException(
            status_code=503,
            detail="Reference training baseline is not available on disk for drift detection.",
        )
    try:
        current_df = _prepare_dataframe(request.flows)
        report = detect_drift(state["reference_df"], current_df, state["num_cols"])
        REQUEST_COUNT.labels(endpoint="/drift", status="200").inc()
        return DriftResponse(**report)
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/drift", status="500").inc()
        raise HTTPException(status_code=500, detail=f"Drift check failed: {exc}") from exc


@app.get("/metrics", tags=["Observability"])
async def prometheus_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)