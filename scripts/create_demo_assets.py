from pathlib import Path

import pandas as pd
from scapy.all import IP, ICMP, Raw, TCP, wrpcap
from sklearn.model_selection import train_test_split

from src.config import load_config, resolve_path


def create_holdout_sample(cfg: dict, out_path: Path, n_samples: int = 2000) -> None:
    df = pd.read_parquet(resolve_path(cfg["data"]["processed_path"]))
    target_col = cfg["features"]["target_col"]

    # Reconstruct the exact unseen 20% holdout split used during evaluation
    _, df_test = train_test_split(
        df,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        shuffle=True,
        stratify=df[target_col],
    )

    if len(df_test) > n_samples:
        _, sample_df = train_test_split(
            df_test,
            test_size=n_samples,
            random_state=cfg["data"]["random_state"],
            stratify=df_test[target_col],
        )
    else:
        sample_df = df_test.copy()

    sample_df = sample_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_parquet(out_path, index=False)
    print(f"Saved unseen holdout sample ({len(sample_df):,} rows) -> {out_path}")


def create_sample_pcap(out_path: Path) -> None:
    packets = []

    # 1. Normal MQTT PUBLISH packets (port 1883)
    topic = b"Temperature_and_Humidity"
    msg = b"temp=23.5,hum=54"
    mqtt_publish = (
        bytes([0x30, 2 + len(topic) + len(msg)])
        + len(topic).to_bytes(2, "big")
        + topic
        + msg
    )
    for i in range(6):
        packets.append(
            IP(src=f"10.10.1.{10 + i}", dst="10.10.0.5")
            / TCP(sport=50000 + i, dport=1883, flags="PA", ack=145 + i)
            / Raw(load=mqtt_publish)
        )

    # 2. HTTP SQL Injection attempts (port 80)
    sqli_req = (
        b"GET /portal/login.php?user=admin&id=1%27%20OR%20%271%27=%271 HTTP/1.1\r\n"
        b"Host: campus-portal.edu\r\n"
        b"Content-Length: 280\r\n\r\n"
        + b"A" * 280
    )
    for i in range(4):
        packets.append(
            IP(src="192.168.50.99", dst="10.10.0.10")
            / TCP(sport=42000 + i, dport=80, flags="PA", ack=100 + i)
            / Raw(load=sqli_req)
        )

    # 3. ICMP Ping Flood (DDoS_ICMP)
    for seq in range(1, 7):
        packets.append(IP(src="172.16.9.44", dst="10.10.0.1") / ICMP(seq=18430 + seq))

    # 4. TCP Port Scan (SYN/RST probes)
    for port in (21, 22, 23, 80, 443, 8080):
        packets.append(
            IP(src="192.168.50.77", dst="10.10.0.20")
            / TCP(sport=55123, dport=port, flags="SR")
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrpcap(str(out_path), packets)
    print(f"Saved sample PCAP ({len(packets)} packets) -> {out_path}")


if __name__ == "__main__":
    cfg = load_config("configs/edge_iiot.yaml")
    create_holdout_sample(cfg, Path("data/demo/campus_holdout_sample.parquet"))
    create_sample_pcap(Path("data/demo/sample_campus_capture.pcap"))