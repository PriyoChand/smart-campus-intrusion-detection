import io
import re
from pathlib import Path
from typing import Any

from scapy.all import ARP, DNS, ICMP, Raw, TCP, UDP, rdpcap

HTTP_REQ_RE = re.compile(
    rb"^(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+(\S+)\s+(HTTP/\d\.\d)"
)
CONTENT_LEN_RE = re.compile(rb"Content-Length:\s*(\d+)", re.IGNORECASE)
REFERER_RE = re.compile(rb"Referer:\s*([^\r\n]+)", re.IGNORECASE)


def _extract_http_fields(payload: bytes) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    match = HTTP_REQ_RE.match(payload)
    if not match:
        return fields

    method = match.group(1).decode("utf-8", errors="ignore")
    full_uri = match.group(2).decode("utf-8", errors="ignore")
    version = match.group(3).decode("utf-8", errors="ignore")

    fields["http.request.method"] = method
    fields["http.request.full_uri"] = full_uri
    fields["http.request.version"] = version

    if "?" in full_uri:
        fields["http.request.uri.query"] = full_uri.split("?", 1)[1]

    cl_match = CONTENT_LEN_RE.search(payload)
    if cl_match:
        fields["http.content_length"] = float(cl_match.group(1))

    ref_match = REFERER_RE.search(payload)
    if ref_match:
        fields["http.referer"] = ref_match.group(1).decode("utf-8", errors="ignore").strip()

    header_end = payload.find(b"\r\n\r\n")
    if header_end != -1:
        body = payload[header_end + 4 :]
        if body:
            fields["http.file_data"] = body.decode("utf-8", errors="ignore")
            if "http.content_length" not in fields:
                fields["http.content_length"] = float(len(body))

    return fields


def _extract_mqtt_fields(payload: bytes) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if len(payload) < 2:
        return fields

    hdr_byte = payload[0]
    msg_type = (hdr_byte >> 4) & 0x0F
    if msg_type < 1 or msg_type > 14:
        return fields

    fields["mqtt.hdrflags"] = float(hdr_byte)
    fields["mqtt.len"] = float(payload[1])

    # CONNECT packet (type 1)
    if msg_type == 1 and b"MQTT" in payload[:12]:
        fields["mqtt.protoname"] = "MQTT"
        fields["mqtt.ver"] = 4.0
    # PUBLISH packet (type 3)
    elif msg_type == 3 and len(payload) >= 4:
        topic_len = int.from_bytes(payload[2:4], byteorder="big")
        if 0 < topic_len <= len(payload) - 4:
            topic = payload[4 : 4 + topic_len].decode("utf-8", errors="ignore")
            msg = payload[4 + topic_len :].decode("utf-8", errors="ignore")
            fields["mqtt.protoname"] = "MQTT"
            fields["mqtt.topic_len"] = float(topic_len)
            fields["mqtt.topic"] = topic
            if msg:
                fields["mqtt.msg"] = msg

    return fields


def parse_packet(pkt, prev_udp_time: float | None = None) -> tuple[dict[str, Any], float | None]:
    row: dict[str, Any] = {}

    if pkt.haslayer(ARP):
        arp = pkt[ARP]
        row["arp.opcode"] = float(arp.op)
        row["arp.hw.size"] = float(arp.hwlen)

    if pkt.haslayer(ICMP):
        icmp = pkt[ICMP]
        row["icmp.checksum"] = float(icmp.chksum or 0)
        row["icmp.seq_le"] = float(getattr(icmp, "seq", 0) or 0)

    if pkt.haslayer(TCP):
        tcp = pkt[TCP]
        flags_int = int(tcp.flags)
        row["tcp.dstport"] = int(tcp.dport)
        row["tcp.flags"] = float(flags_int)
        row["tcp.flags.ack"] = 1.0 if (flags_int & 0x10) else 0.0
        row["tcp.ack"] = float(tcp.ack)
        row["tcp.checksum"] = float(tcp.chksum or 0)
        row["tcp.connection.fin"] = 1.0 if (flags_int & 0x01) else 0.0
        row["tcp.connection.syn"] = 1.0 if (flags_int & 0x02) else 0.0
        row["tcp.connection.rst"] = 1.0 if (flags_int & 0x04) else 0.0
        row["tcp.connection.synack"] = 1.0 if (flags_int & 0x12) == 0x12 else 0.0

        if tcp.options:
            row["tcp.options"] = str(tcp.options)

        raw_bytes = bytes(tcp.payload) if tcp.payload else b""
        row["tcp.len"] = float(len(raw_bytes))
        if raw_bytes:
            row["tcp.payload"] = raw_bytes.hex()
            row.update(_extract_http_fields(raw_bytes))
            if tcp.dport in (1883, 8883) or tcp.sport in (1883, 8883):
                row.update(_extract_mqtt_fields(raw_bytes))

    if pkt.haslayer(UDP):
        udp = pkt[UDP]
        row["udp.port"] = int(udp.dport)
        pkt_time = float(pkt.time)
        row["udp.time_delta"] = (
            round(pkt_time - prev_udp_time, 6) if prev_udp_time is not None else 0.0
        )
        prev_udp_time = pkt_time

    if pkt.haslayer(DNS) and pkt[DNS].qd is not None:
        qname = pkt[DNS].qd.qname.decode("utf-8", errors="ignore").rstrip(".")
        row["dns.qry.name"] = float(len(qname))
        row["dns.qry.name.len"] = qname if qname else "0"
        row["dns.qry.qu"] = float(pkt[DNS].qdcount)

    # Guarantee at least one key for non-IP/L2 frames
    if not row:
        row["tcp.len"] = float(len(pkt))

    return row, prev_udp_time


def parse_pcap_bytes(pcap_bytes: bytes, max_packets: int = 5000) -> list[dict[str, Any]]:
    packets = rdpcap(io.BytesIO(pcap_bytes), count=max_packets)
    flows: list[dict[str, Any]] = []
    prev_udp_time: float | None = None

    for pkt in packets:
        row, prev_udp_time = parse_packet(pkt, prev_udp_time)
        flows.append(row)

    return flows


def parse_pcap_file(path: str | Path, max_packets: int = 5000) -> list[dict[str, Any]]:
    return parse_pcap_bytes(Path(path).read_bytes(), max_packets=max_packets)