import argparse
import pandas as pd

from src.config import load_config, resolve_path
from src.features import engineer_features, get_feature_columns


def run_preprocess(config_path: str) -> None:
    cfg = load_config(config_path)
    raw_path = resolve_path(cfg["data"]["raw_path"])
    out_path = resolve_path(cfg["data"]["processed_path"])

    df = pd.read_csv(raw_path, low_memory=False)
    print(f"[{cfg['dataset_name']}] Loaded raw data: {df.shape}")

    df = engineer_features(df, cfg)

    num_cols, cat_cols = get_feature_columns(df, cfg)
    dead_cols = [c for c in num_cols + cat_cols if df[c].nunique() <= 1]
    if dead_cols:
        print(f"Dropping zero-variance features: {dead_cols}")
        df.drop(columns=dead_cols, inplace=True)
        num_cols = [c for c in num_cols if c not in dead_cols]
        cat_cols = [c for c in cat_cols if c not in dead_cols]

    n_before = len(df)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(
        f"Dropped {n_before - len(df):,} duplicates -> Saved {df.shape} "
        f"({len(num_cols)} num, {len(cat_cols)} cat) to {out_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess raw intrusion dataset to Parquet.")
    parser.add_argument("--config", default="configs/edge_iiot.yaml", help="Path to YAML config.")
    args = parser.parse_args()
    run_preprocess(args.config)