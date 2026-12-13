import argparse
import json
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from src.config import load_config, resolve_path
from src.features import get_feature_columns

matplotlib.use("Agg")  # Headless backend for CI/Docker


def save_confusion_matrix(y_true, y_pred, class_names, out_path) -> None:
    plt.figure(figsize=(14, 10))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Holdout Confusion Matrix", fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def log_to_mlflow(cfg: dict[str, Any], metrics: dict[str, Any], pipeline, gate_passed: bool) -> None:
    import dagshub
    import mlflow
    import mlflow.sklearn

    mlflow_cfg = cfg["mlflow"]
    dagshub.init(
        repo_owner=mlflow_cfg["repo_owner"],
        repo_name=mlflow_cfg["repo_name"],
        mlflow=True,
    )
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    champion = cfg["model"]["champion"]
    run_name = f"{champion}-{metrics['num_features']}feat"

    with mlflow.start_run(run_name=run_name):
        params = {
            "dataset": cfg["dataset_name"],
            "model": champion,
            "num_features": metrics["num_features"],
            **cfg["model"].get(champion, {}),
        }
        mlflow.log_params(params)

        scalar_metrics = {
            k: v
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and k != "num_features"
        }
        mlflow.log_metrics(scalar_metrics)
        mlflow.log_artifact(str(resolve_path(cfg["artifacts"]["metrics_path"])))
        mlflow.log_artifact(str(resolve_path(cfg["artifacts"]["confusion_matrix_path"])))

        if gate_passed:
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="ids_pipeline",
                skops_trusted_types=[
                 "numpy.dtype",
                 "xgboost.core.Booster",
                 "xgboost.sklearn.XGBClassifier",
             ],
                registered_model_name=mlflow_cfg["registered_model_name"],
            )
            print(f"Registered model to MLflow: {mlflow_cfg['registered_model_name']}")
        else:
            print("Quality gate failed — model logged as run only, not registered.")


def run_evaluate(config_path: str, log_mlflow: bool = False) -> None:
    cfg = load_config(config_path)
    df = pd.read_parquet(resolve_path(cfg["data"]["processed_path"]))

    target_col = cfg["features"]["target_col"]
    num_cols, cat_cols = get_feature_columns(df, cfg)
    X = df[num_cols + cat_cols]

    pipeline = joblib.load(resolve_path(cfg["artifacts"]["pipeline_path"]))
    le = joblib.load(resolve_path(cfg["artifacts"]["encoder_path"]))
    y = le.transform(df[target_col])

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        shuffle=True,
        stratify=y,
    )

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    normal_class = cfg["features"]["normal_class"]
    normal_id = le.transform([normal_class])[0]
    y_test_bin = (y_test != normal_id).astype(int)
    y_pred_bin = (y_pred != normal_id).astype(int)
    bin_acc = accuracy_score(y_test_bin, y_pred_bin)
    bin_f1 = f1_score(y_test_bin, y_pred_bin)

    print(
        f"[{cfg['dataset_name']}] Holdout -> "
        f"Acc: {acc:.4f} | Macro F1: {macro_f1:.4f} | "
        f"Binary Acc: {bin_acc:.4f} | Binary F1: {bin_f1:.4f}"
    )
    print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4))

    cm_path = resolve_path(cfg["artifacts"]["confusion_matrix_path"])
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(y_test, y_pred, le.classes_, cm_path)

    metrics: dict[str, Any] = {
        "dataset": cfg["dataset_name"],
        "model": cfg["model"]["champion"],
        "num_features": len(num_cols) + len(cat_cols),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "classes": le.classes_.tolist(),
        "multiclass_accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "binary_accuracy": round(float(bin_acc), 4),
        "binary_f1": round(float(bin_f1), 4),
        "soc_gate": cfg.get("soc_gate", {}),
    }

    cv_path = resolve_path(cfg["artifacts"]["dir"]) / "cv_metrics.json"
    if cv_path.exists():
        with cv_path.open("r", encoding="utf-8") as f:
            metrics.update(json.load(f))

    gates = cfg.get("quality_gates", {})
    min_macro = gates.get("min_macro_f1", 0.0)
    min_bin = gates.get("min_binary_f1", 0.0)
    gate_passed = (macro_f1 >= min_macro) and (bin_f1 >= min_bin)
    metrics["quality_gate_passed"] = bool(gate_passed)

    metrics_path = resolve_path(cfg["artifacts"]["metrics_path"])
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved metrics -> {metrics_path} | Quality Gate Passed: {gate_passed}")

    if log_mlflow:
        log_to_mlflow(cfg, metrics, pipeline, gate_passed)

    if not gate_passed:
        raise SystemExit(
            f"Quality gate failed: Macro F1={macro_f1:.4f} (min {min_macro}), "
            f"Binary F1={bin_f1:.4f} (min {min_bin})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained IDS pipeline.")
    parser.add_argument("--config", default="configs/edge_iiot.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--log-mlflow", action="store_true", help="Log metrics, artifacts, and model to DAGsHub MLflow."
    )
    args = parser.parse_args()
    run_evaluate(args.config, log_mlflow=args.log_mlflow)