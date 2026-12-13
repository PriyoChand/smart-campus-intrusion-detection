from typing import Any
import numpy as np
import pandas as pd

DEFAULT_INACTIVE_TOKENS = frozenset({"0", "0.0", "-", ";", "?", "None", "nan", "NaN", ""})


def compute_payload_length(
    series: pd.Series, inactive_tokens: frozenset[str] = DEFAULT_INACTIVE_TOKENS
) -> np.ndarray:
    s = series.astype(str).str.strip()
    is_inactive = series.isna() | s.isin(inactive_tokens)
    return np.where(is_inactive, 0.0, s.str.len()).astype(np.float32)


def bucket_port(series: pd.Series) -> np.ndarray:
    """Map raw port numbers to IANA service tiers:
    0 = inactive, 1 = well-known (<1024), 2 = registered (1024-49151), 3 = ephemeral (>=49152).
    """
    ports = pd.to_numeric(series, errors="coerce").fillna(0)
    return np.select(
        [ports <= 0, ports < 1024, ports < 49152, ports >= 49152],
        [0, 1, 2, 3],
        default=0,
    ).astype(np.int8)


def get_feature_columns(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    feat_cfg = cfg["features"]
    target_cols = {
        c for c in (feat_cfg.get("target_col"), feat_cfg.get("binary_target_col")) if c
    }
    cat_cols = [c for c in feat_cfg.get("cat_cols", []) if c in df.columns]
    num_cols = [c for c in df.columns if c not in cat_cols and c not in target_cols]
    return num_cols, cat_cols


def engineer_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Apply deterministic, leak-free feature extraction and type normalization.

    Works identically for offline batch preprocessing (with target columns)
    and online FastAPI inference (without target columns).
    """
    out = df.copy()
    feat_cfg = cfg["features"]
    inactive_tokens = frozenset(feat_cfg.get("inactive_tokens", DEFAULT_INACTIVE_TOKENS))

    raw_text_cols = feat_cfg.get("raw_text_cols", [])
    for col in raw_text_cols:
        len_col = col.replace(".", "_") + "_len"
        if col in out.columns:
            out[len_col] = compute_payload_length(out[col], inactive_tokens)
        elif len_col not in out.columns:
            out[len_col] = np.float32(0.0)

    port_cols = feat_cfg.get("port_cols", [])
    for col in port_cols:
        tier_col = col.replace(".", "_") + "_tier"
        if col in out.columns:
            out[tier_col] = bucket_port(out[col])
        elif tier_col not in out.columns:
            out[tier_col] = np.int8(0)

    to_drop = set(feat_cfg.get("drop_cols", [])) | set(raw_text_cols) | set(port_cols)
    existing_drops = [c for c in to_drop if c in out.columns]
    if existing_drops:
        out.drop(columns=existing_drops, inplace=True)

    num_cols, cat_cols = get_feature_columns(out, cfg)
    inactive_list = list(inactive_tokens)

    for col in cat_cols:
        out[col] = (
            out[col]
            .fillna("0")
            .astype(str)
            .str.strip()
            .replace(inactive_list, "0")
        )

    for col in num_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    return out