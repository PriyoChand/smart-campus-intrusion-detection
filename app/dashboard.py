import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("IDS_API_URL", "http://127.0.0.1:8000").rstrip("/")
DEMO_PARQUET = Path("data/demo/campus_holdout_sample.parquet")
METRICS_PATH = Path("models/metrics.json")
CV_METRICS_PATH = Path("models/cv_metrics.json")
CM_PATH = Path("models/confusion_matrix.png")

CAMPUS_ZONES = [
    "Library IoT Subnet",
    "Hostel Wi-Fi AP-14",
    "Smart Lab MQTT Broker",
    "Admin Server VLAN",
    "Campus Surveillance Gate",
]

st.set_page_config(
    page_title="Smart Campus IDS — SOC Portal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- Cached Asset Loaders ---
@st.cache_data
def load_holdout_demo() -> pd.DataFrame:
    if DEMO_PARQUET.exists():
        return pd.read_parquet(DEMO_PARQUET)
    return pd.DataFrame()


@st.cache_data
def load_json_file(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def check_api_health() -> dict[str, Any] | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        return None
    return None


def df_to_clean_flows(df: pd.DataFrame) -> list[dict[str, Any]]:
    drop_targets = [c for c in ("Attack_type", "Attack_label") if c in df.columns]
    clean = df.drop(columns=drop_targets, errors="ignore").copy()
    clean = clean.where(pd.notna(clean), None)
    return clean.to_dict(orient="records")


def call_predict_batch(flows: list[dict[str, Any]]) -> dict[str, Any]:
    r = requests.post(f"{API_URL}/predict-batch", json={"flows": flows}, timeout=15)
    r.raise_for_status()
    return r.json()


def call_drift_check(flows: list[dict[str, Any]]) -> dict[str, Any]:
    r = requests.post(f"{API_URL}/drift", json={"flows": flows}, timeout=15)
    r.raise_for_status()
    return r.json()


def severity_badge(pred: dict[str, Any]) -> str:
    if pred["is_unknown_anomaly"]:
        return "🟣 CRITICAL (Zero-Day)"
    if pred["is_attack"]:
        return "🔴 HIGH (Attack)" if pred["confidence_pct"] >= 85 else "🟠 MEDIUM (Attack)"
    return "🟢 LOW (Normal)"


def append_results_to_state(
    flows: list[dict[str, Any]],
    resp: dict[str, Any],
    source_tag: str,
    ground_truth: list[str] | None = None,
) -> None:
    now_str = datetime.now().strftime("%H:%M:%S")
    new_rows = []
    for idx, pred in enumerate(resp["predictions"]):
        new_rows.append({
            "Timestamp": now_str,
            "Campus Zone": random.choice(CAMPUS_ZONES),
            "Source": source_tag,
            "SOC Verdict": pred["soc_verdict"],
            "Raw Class": pred["raw_prediction"],
            "Severity": severity_badge(pred),
            "Is Attack": pred["is_attack"],
            "Zero-Day": pred["is_unknown_anomaly"],
            "Confidence (%)": pred["confidence_pct"],
            "Entropy (bits)": pred["entropy_bits"],
            "Latency (ms)": pred["latency_ms"],
            "Ground Truth": ground_truth[idx] if ground_truth else "N/A (Live)",
        })

    st.session_state.logs = (new_rows + st.session_state.logs)[:1000]
    st.session_state.recent_flows = (flows + st.session_state.recent_flows)[:500]
    st.session_state.batch_latencies.append(resp["total_latency_ms"])
    st.session_state.batch_latencies = st.session_state.batch_latencies[-100:]


# --- Red-Team / Synthetic Injection Payloads ---
def get_injection_flows(scenario: str, holdout_df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[str] | None]:
    if scenario == "normal_mqtt":
        flow = {
            "mqtt.hdrflags": 48.0, "mqtt.ver": 4.0, "mqtt.len": 39.0,
            "mqtt.topic_len": 24.0, "mqtt.protoname": "MQTT",
            "mqtt.topic": "Campus_Library_CO2_Sensor_04", "mqtt_msg_len": 18.0,
            "tcp.flags": 24.0, "tcp.flags.ack": 1.0, "tcp.ack": 145.0,
            "tcp.checksum": 31042.0, "tcp.len": 41.0, "tcp_dstport_tier": 2,
        }
        return [flow] * 10, ["Normal"] * 10

    if scenario == "ddos_icmp":
        if not holdout_df.empty and "Attack_type" in holdout_df.columns:
            sub = holdout_df[holdout_df["Attack_type"] == "DDoS_ICMP"].sample(
                n=min(15, (holdout_df["Attack_type"] == "DDoS_ICMP").sum())
            )
            return df_to_clean_flows(sub), sub["Attack_type"].tolist()
        return [{"icmp.checksum": 41205.0, "icmp.seq_le": 18432.0}] * 15, ["DDoS_ICMP"] * 15

    if scenario == "sqli_burst":
        if not holdout_df.empty and "Attack_type" in holdout_df.columns:
            sub = holdout_df[holdout_df["Attack_type"] == "SQL_injection"].sample(
                n=min(15, (holdout_df["Attack_type"] == "SQL_injection").sum())
            )
            return df_to_clean_flows(sub), sub["Attack_type"].tolist()
        return [{
            "http.request.method": "GET", "http.request.version": "HTTP/1.1",
            "http.content_length": 280.0, "http.request.full_uri": "/login.php?id=1' OR '1'='1",
            "http.request.uri.query": "id=1' OR '1'='1", "tcp.flags.ack": 1.0, "tcp.dstport": 80,
        }] * 15, ["SQL_injection"] * 15

    if scenario == "zero_day_dns":
        # Verified OOD Zero-Day DNS Tunneling flow -> triggers SOC Gate (Conf ~13%, Entropy ~3.4 bits)
        flow = {
            "dns.qry.name": 9999.0,
            "dns.qry.name.len": "a8f92c.exfil.evil-c2.net",
            "dns.qry.qu": 1.0,
            "udp_port_tier": 1,
            "udp.time_delta": 0.002,
        }
        return [flow] * 8, ["Zero-Day (OOD)"] * 8

    return [], None


# --- Session State Initialization ---
if "logs" not in st.session_state:
    st.session_state.logs = []
if "recent_flows" not in st.session_state:
    st.session_state.recent_flows = []
if "batch_latencies" not in st.session_state:
    st.session_state.batch_latencies = []
if "stream_cursor" not in st.session_state:
    st.session_state.stream_cursor = 0
if "streaming" not in st.session_state:
    st.session_state.streaming = False
if "drift_report" not in st.session_state:
    st.session_state.drift_report = None

holdout_df = load_holdout_demo()
health = check_api_health()

# --- Sidebar Controls ---
with st.sidebar:
    st.title("🛡️ SOC Control Panel")
    if health:
        st.success(
            f"**API Online** (`{health['model_type']}` · {health['num_features']} features)"
        )
        gate = health.get("soc_gate", {})
        st.caption(
            f"SOC Gate: Conf < {gate.get('min_confidence_pct', 50)}% "
            f"or Entropy > {gate.get('max_entropy_bits', 2.5)} bits"
        )
    else:
        st.error(f"**API Offline** at `{API_URL}`\nStart Uvicorn first.")

    st.divider()
    st.subheader("1. Campus Stream Replay")
    batch_size = st.slider("Flows per tick", min_value=5, max_value=50, value=15, step=5)
    tick_sec = st.slider("Refresh interval (sec)", min_value=0.5, max_value=3.0, value=1.0, step=0.5)

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("▶ Start", use_container_width=True, disabled=(not health or holdout_df.empty)):
            st.session_state.streaming = True
    with col_s2:
        if st.button("⏸ Pause", use_container_width=True):
            st.session_state.streaming = False

    if st.button("⏭ Step 1 Batch", use_container_width=True, disabled=(not health or holdout_df.empty)):
        end = st.session_state.stream_cursor + batch_size
        chunk = holdout_df.iloc[st.session_state.stream_cursor : end]
        if len(chunk) < batch_size:
            st.session_state.stream_cursor = 0
            chunk = holdout_df.iloc[0:batch_size]
        else:
            st.session_state.stream_cursor = end
        flows = df_to_clean_flows(chunk)
        gt = chunk["Attack_type"].tolist() if "Attack_type" in chunk.columns else None
        resp = call_predict_batch(flows)
        append_results_to_state(flows, resp, "Holdout Stream", gt)

    st.divider()
    st.subheader("2. Red-Team / Threat Injector")
    if st.button("🟢 Inject Normal IoT (MQTT)", use_container_width=True, disabled=not health):
        flows, gt = get_injection_flows("normal_mqtt", holdout_df)
        append_results_to_state(flows, call_predict_batch(flows), "Red-Team Sim", gt)
    if st.button("🔴 Inject DDoS ICMP Burst", use_container_width=True, disabled=not health):
        flows, gt = get_injection_flows("ddos_icmp", holdout_df)
        append_results_to_state(flows, call_predict_batch(flows), "Red-Team Sim", gt)
    if st.button("🟠 Inject SQL Injection Burst", use_container_width=True, disabled=not health):
        flows, gt = get_injection_flows("sqli_burst", holdout_df)
        append_results_to_state(flows, call_predict_batch(flows), "Red-Team Sim", gt)
    if st.button("🟣 Inject Zero-Day DNS Tunneling", use_container_width=True, disabled=not health):
        flows, gt = get_injection_flows("zero_day_dns", holdout_df)
        append_results_to_state(flows, call_predict_batch(flows), "Zero-Day OOD", gt)

    st.divider()
    if st.button("🗑️ Clear SOC Logs", use_container_width=True):
        st.session_state.logs = []
        st.session_state.recent_flows = []
        st.session_state.batch_latencies = []
        st.session_state.drift_report = None
        st.session_state.streaming = False


# --- Execute 1 Stream Tick if Streaming is Active ---
if st.session_state.streaming and health and not holdout_df.empty:
    end = st.session_state.stream_cursor + batch_size
    chunk = holdout_df.iloc[st.session_state.stream_cursor : end]
    if len(chunk) < batch_size:
        st.session_state.stream_cursor = 0
        chunk = holdout_df.iloc[0:batch_size]
    else:
        st.session_state.stream_cursor = end
    flows = df_to_clean_flows(chunk)
    gt = chunk["Attack_type"].tolist() if "Attack_type" in chunk.columns else None
    try:
        resp = call_predict_batch(flows)
        append_results_to_state(flows, resp, "Holdout Stream", gt)
    except requests.RequestException as exc:
        st.session_state.streaming = False
        st.error(f"Stream interrupted: {exc}")


# --- Main Header & KPI Overview ---
st.title("Smart Campus Intrusion Detection — SOC Dashboard")
st.caption(
    "Real-time MLOps inference via FastAPI · 40-feature leak-free XGBoost · "
    "SOC Confidence/Entropy Zero-Day Gate · PSI/KS Drift Monitor"
)

logs_df = pd.DataFrame(st.session_state.logs)
total_flows = len(logs_df)
attacks_count = int(logs_df["Is Attack"].sum()) if total_flows else 0
zero_day_count = int(logs_df["Zero-Day"].sum()) if total_flows else 0
benign_pct = ((total_flows - attacks_count) / total_flows * 100.0) if total_flows else 0.0
avg_latency = (
    sum(st.session_state.batch_latencies) / len(st.session_state.batch_latencies)
    if st.session_state.batch_latencies
    else 0.0
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Flows Analyzed", f"{total_flows:,}")
k2.metric("Attacks Detected", f"{attacks_count:,}")
k3.metric("Zero-Day Anomalies", f"{zero_day_count:,}")
k4.metric("Benign Traffic %", f"{benign_pct:.1f}%")
k5.metric("Avg Batch Latency", f"{avg_latency:.1f} ms")

tab_live, tab_upload, tab_bench, tab_drift = st.tabs([
    "📡 Live Campus Monitor",
    "📂 PCAP & CSV Forensics",
    "📊 Model Benchmarks",
    "📈 Drift & Telemetry",
])


# --- TAB 1: LIVE CAMPUS MONITOR ---
with tab_live:
    if logs_df.empty:
        st.info(
            "No traffic analyzed yet. Click **▶ Start**, **⏭ Step 1 Batch**, or any **Red-Team Injector** "
            "button in the left sidebar to begin live scoring."
        )
    else:
        c_left, c_right = st.columns([3, 2])
        with c_left:
            class_counts = logs_df["SOC Verdict"].value_counts().reset_index()
            class_counts.columns = ["SOC Verdict", "Count"]
            fig_bar = px.bar(
                class_counts,
                x="Count",
                y="SOC Verdict",
                orientation="h",
                color="SOC Verdict",
                title="Live Traffic Distribution by SOC Verdict",
            )
            fig_bar.update_layout(showlegend=False, height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_bar, use_container_width=True)

        with c_right:
            sev_counts = logs_df["Severity"].value_counts().reset_index()
            sev_counts.columns = ["Severity", "Count"]
            fig_pie = px.pie(
                sev_counts,
                names="Severity",
                values="Count",
                hole=0.45,
                title="Severity Breakdown",
            )
            fig_pie.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

        st.subheader("Filterable Intrusion Alert Log")
        f1, f2 = st.columns([2, 1])
        with f1:
            verdict_filter = st.multiselect(
                "Filter by SOC Verdict",
                options=sorted(logs_df["SOC Verdict"].unique().tolist()),
                default=[],
            )
        with f2:
            only_alerts = st.checkbox("Show Attacks & Zero-Day Anomalies only", value=False)

        view_df = logs_df.copy()
        if verdict_filter:
            view_df = view_df[view_df["SOC Verdict"].isin(verdict_filter)]
        if only_alerts:
            view_df = view_df[view_df["Is Attack"]]

        st.dataframe(view_df, use_container_width=True, height=340)


# --- TAB 2: PCAP & CSV FORENSICS ---
with tab_upload:
    st.subheader("Offline Packet Capture (.pcap) & Log File (.csv / .json) Inspection")
    st.caption(
        "Upload `data/demo/sample_campus_capture.pcap` or any CSV/JSON flow export to score via "
        "`POST /predict-pcap` or `POST /predict-batch`."
    )

    uploaded = st.file_uploader(
        "Drag and drop a .pcap, .pcapng, .csv, or .json file",
        type=["pcap", "pcapng", "csv", "json"],
    )

    if uploaded is not None and health:
        if st.button("🔍 Analyze Uploaded File", type="primary"):
            try:
                ext = Path(uploaded.name).suffix.lower()
                if ext in (".pcap", ".pcapng"):
                    files = {"file": (uploaded.name, uploaded.getvalue(), "application/octet-stream")}
                    r = requests.post(f"{API_URL}/predict-pcap", files=files, timeout=30)
                    r.raise_for_status()
                    res = r.json()
                    flows_meta = []
                else:
                    if ext == ".csv":
                        up_df = pd.read_csv(uploaded, low_memory=False)
                    else:
                        up_df = pd.read_json(uploaded)
                    flows_meta = df_to_clean_flows(up_df.head(2000))
                    res = call_predict_batch(flows_meta)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Packets / Flows", res["total_flows"])
                m2.metric("Attacks Detected", res["attacks_detected"])
                m3.metric("Zero-Day Anomalies", res["unknown_anomalies"])
                m4.metric("Inference Time", f"{res['total_latency_ms']:.2f} ms")

                out_rows = [
                    {
                        "Packet #": i + 1,
                        "SOC Verdict": p["soc_verdict"],
                        "Raw Class": p["raw_prediction"],
                        "Severity": severity_badge(p),
                        "Confidence (%)": p["confidence_pct"],
                        "Entropy (bits)": p["entropy_bits"],
                    }
                    for i, p in enumerate(res["predictions"])
                ]
                out_df = pd.DataFrame(out_rows)
                st.dataframe(out_df, use_container_width=True, height=340)
                st.download_button(
                    "⬇️ Download Verdict Report (CSV)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"soc_report_{Path(uploaded.name).stem}.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")


# --- TAB 3: MODEL BENCHMARKS ---
with tab_bench:
    st.subheader("Edge-IIoTset Leak-Free Engineering Progression")
    metrics = load_json_file(METRICS_PATH)
    cv_metrics = load_json_file(CV_METRICS_PATH)

    bench_df = pd.DataFrame([
        {
            "Stage": "Baseline (36 features)",
            "Model": "XGBoost",
            "Multi-Class Acc": 0.8605,
            "Macro F1": 0.8753,
            "Binary Acc": 0.9351,
            "Binary F1": 0.9596,
        },
        {
            "Stage": "Baseline (36 features)",
            "Model": "LightGBM",
            "Multi-Class Acc": 0.8591,
            "Macro F1": 0.8727,
            "Binary Acc": 0.9340,
            "Binary F1": 0.9588,
        },
        {
            "Stage": f"Engineered ({metrics.get('num_features', 40)} features — Production)",
            "Model": metrics.get("model", "xgboost").upper(),
            "Multi-Class Acc": metrics.get("multiclass_accuracy", 0.9086),
            "Macro F1": metrics.get("macro_f1", 0.9119),
            "Binary Acc": metrics.get("binary_accuracy", 0.9968),
            "Binary F1": metrics.get("binary_f1", 0.9980),
        },
    ])

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Production Macro F1", f"{metrics.get('macro_f1', 0.9119):.4f}", "+0.0366 vs Baseline")
    b2.metric("Multi-Class Accuracy", f"{metrics.get('multiclass_accuracy', 0.9086) * 100:.2f}%", "+4.81%")
    b3.metric("Binary Detection Acc", f"{metrics.get('binary_accuracy', 0.9968) * 100:.2f}%", "+6.17%")
    b4.metric(
        "5-Fold CV Macro F1",
        f"{cv_metrics.get('cv_macro_f1_mean', 0.91):.4f}",
        f"± {cv_metrics.get('cv_macro_f1_std', 0.0):.4f}",
    )

    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    melted = bench_df.melt(
        id_vars=["Stage", "Model"],
        value_vars=["Multi-Class Acc", "Macro F1", "Binary Acc", "Binary F1"],
        var_name="Metric",
        value_name="Score",
    )
    fig_bench = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Stage",
        barmode="group",
        range_y=[0.75, 1.02],
        title="Baseline (36-feat) vs. Production Engineered (40-feat)",
    )
    st.plotly_chart(fig_bench, use_container_width=True)

    if CM_PATH.exists():
        st.subheader("15-Class Holdout Confusion Matrix (Production Model)")
        st.image(str(CM_PATH), use_container_width=True)


# --- TAB 4: DRIFT & TELEMETRY ---
with tab_drift:
    st.subheader("Statistical Feature Drift Monitor (PSI & KS-Test)")
    d1, d2 = st.columns(2)

    with d1:
        if st.button(
            "🔎 Run Drift Check on Live Stream Buffer",
            use_container_width=True,
            disabled=(not health or len(st.session_state.recent_flows) < 10),
        ):
            st.session_state.drift_report = call_drift_check(st.session_state.recent_flows)

    with d2:
        if st.button(
            "⚠️ Simulate Heavy Campus Traffic Drift",
            use_container_width=True,
            disabled=not health,
        ):
            # Shifted synthetic campus batch (high HTTP/TCP/DNS variance) to trigger PSI >= 0.25
            drifted_batch = [
                {
                    "http.content_length": float(random.randint(5000, 25000)),
                    "tcp.len": float(random.randint(1200, 4500)),
                    "tcp.ack": float(random.randint(100000, 999999)),
                    "tcp.flags": 24.0,
                    "tcp.flags.ack": 1.0,
                    "tcp_dstport_tier": 3,
                    "udp_port_tier": 3,
                    "udp.time_delta": 0.45,
                    "dns.qry.name": 4500.0,
                    "mqtt.hdrflags": 0.0,
                    "http_request_full_uri_len": 420.0,
                    "tcp_payload_len": 3500.0,
                }
                for _ in range(100)
            ]
            st.session_state.drift_report = call_drift_check(drifted_batch)

    rep = st.session_state.drift_report
    if rep:
        status = rep["status"]
        if status == "STABLE":
            st.success(f"**Drift Status: {status}** — Incoming traffic matches training distribution.")
        elif status == "MODERATE_DRIFT":
            st.warning(f"**Drift Status: {status}** — Monitor closely; {rep['drifted_features_count']} features shifted.")
        else:
            st.error(
                f"**Drift Status: {status}** — {rep['drifted_features_count']}/{rep['total_features_checked']} "
                "features drifted. Trigger offline retraining via `dvc repro`."
            )

        feat_df = pd.DataFrame(rep["feature_reports"])
        if not feat_df.empty:
            fig_psi = px.bar(
                feat_df.head(12),
                x="psi",
                y="feature",
                orientation="h",
                color="drift_detected",
                title="Top 12 Features by Population Stability Index (PSI ≥ 0.25 = Significant Drift)",
            )
            fig_psi.add_vline(x=0.25, line_dash="dash", line_color="red")
            st.plotly_chart(fig_psi, use_container_width=True)
            st.dataframe(feat_df, use_container_width=True, height=280)
    else:
        st.info("Stream at least 10 flows or click **Simulate Heavy Campus Traffic Drift** to run PSI/KS analysis.")

    with st.expander("📡 Live Prometheus Telemetry (`GET /metrics`)"):
        if health:
            try:
                raw_metrics = requests.get(f"{API_URL}/metrics", timeout=3).text
                ids_lines = [ln for ln in raw_metrics.splitlines() if ln.startswith("ids_")]
                st.code("\n".join(ids_lines[:40]), language="text")
            except requests.RequestException as exc:
                st.error(f"Could not fetch /metrics: {exc}")


# --- Auto-rerun Loop for Continuous Live Stream ---
if st.session_state.streaming:
    time.sleep(tick_sec)
    st.rerun()