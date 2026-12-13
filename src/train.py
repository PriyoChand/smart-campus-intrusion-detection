import argparse
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from xgboost import XGBClassifier

from src.config import load_config, resolve_path
from src.features import get_feature_columns


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="0")),
                    (
                        "encoder",
                        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    ),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_classifier(cfg: dict[str, Any]):
    champion = cfg["model"]["champion"].lower()
    seed = cfg["data"]["random_state"]
    params = dict(cfg["model"].get(champion, {}))
    params["random_state"] = seed

    if champion == "xgboost":
        return XGBClassifier(**params)
    if champion == "lightgbm":
        return LGBMClassifier(**params)
    if champion == "random_forest":
        return RandomForestClassifier(**params)
    raise ValueError(f"Unsupported model champion: {champion}")


def run_train(config_path: str, skip_cv: bool = False) -> None:
    cfg = load_config(config_path)
    processed_path = resolve_path(cfg["data"]["processed_path"])
    df = pd.read_parquet(processed_path)

    target_col = cfg["features"]["target_col"]
    num_cols, cat_cols = get_feature_columns(df, cfg)
    X = df[num_cols + cat_cols]

    le = LabelEncoder()
    y = le.fit_transform(df[target_col])

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        shuffle=True,
        stratify=y,
    )

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(num_cols, cat_cols)),
        ("classifier", build_classifier(cfg)),
    ])

    cv_summary = {}
    if not skip_cv:
        cv_folds = cfg["data"].get("cv_folds", 5)
        cv = StratifiedKFold(
            n_splits=cv_folds, shuffle=True, random_state=cfg["data"]["random_state"]
        )
        print(f"Running {cv_folds}-fold Stratified CV for {cfg['model']['champion']}...")
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1
        )
        cv_summary = {
            "cv_folds": cv_folds,
            "cv_macro_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_macro_f1_std": round(float(np.std(cv_scores)), 4),
        }
        print(
            f"CV Macro F1: {cv_summary['cv_macro_f1_mean']:.4f} "
            f"+/- {cv_summary['cv_macro_f1_std']:.4f}"
        )

    print(f"Fitting final {cfg['model']['champion']} pipeline on {X_train.shape}...")
    pipeline.fit(X_train, y_train)

    artifacts_dir = resolve_path(cfg["artifacts"]["dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = resolve_path(cfg["artifacts"]["pipeline_path"])
    encoder_path = resolve_path(cfg["artifacts"]["encoder_path"])
    joblib.dump(pipeline, pipeline_path, compress=3)
    joblib.dump(le, encoder_path, compress=3)

    if cv_summary:
        cv_path = artifacts_dir / "cv_metrics.json"
        with cv_path.open("w", encoding="utf-8") as f:
            json.dump(cv_summary, f, indent=2)

    print(f"Saved pipeline -> {pipeline_path}")
    print(f"Saved label encoder -> {encoder_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IDS model pipeline.")
    parser.add_argument("--config", default="configs/edge_iiot.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--skip-cv", action="store_true", help="Skip Stratified K-Fold CV for faster local runs."
    )
    args = parser.parse_args()
    run_train(args.config, skip_cv=args.skip_cv)