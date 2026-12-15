from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(
    expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-6
) -> float:
    """Compute Population Stability Index (PSI) between reference and incoming arrays.

    Standard thresholds:
      < 0.10 : No significant drift
      0.10 - 0.25 : Moderate drift (monitor closely)
      >= 0.25 : Significant drift (retraining recommended)
    """
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 2:
        # Reference column is nearly constant; flag drift if incoming values deviate
        return 0.0 if np.allclose(actual, expected[0]) else 0.25

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / len(expected), eps, None)
    act_pct = np.clip(act_counts / len(actual), eps, None)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    num_cols: list[str],
    psi_threshold: float = 0.25,
    ks_alpha: float = 0.05,
    ks_min_stat: float = 0.15,
) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    drifted_features: list[str] = []

    for col in num_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        psi_val = compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)

        is_drifted = bool(psi_val >= psi_threshold or (ks_p < ks_alpha and ks_stat >= ks_min_stat))
        if is_drifted:
            drifted_features.append(col)

        reports.append({
            "feature": col,
            "psi": round(float(psi_val), 4),
            "ks_statistic": round(float(ks_stat), 4),
            "ks_p_value": round(float(ks_p), 6),
            "drift_detected": is_drifted,
        })

    reports.sort(key=lambda r: r["psi"], reverse=True)
    checked = len(reports)
    drift_share = (len(drifted_features) / checked) if checked > 0 else 0.0

    if drift_share >= 0.25:
        status = "SIGNIFICANT_DRIFT"
    elif drift_share >= 0.10:
        status = "MODERATE_DRIFT"
    else:
        status = "STABLE"

    return {
        "status": status,
        "drift_detected": status != "STABLE",
        "total_features_checked": checked,
        "drifted_features_count": len(drifted_features),
        "drifted_features": drifted_features,
        "feature_reports": reports,
    }