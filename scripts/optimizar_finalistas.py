"""
Optimiza LR, LightGBM y EBM sobre el escenario final de cada dataset.

La seleccion usa exclusivamente train con validacion cruzada estratificada.
Despues repite dos ajustes con la misma semilla para comprobar estabilidad.

Uso:
  python scripts/optimizar_finalistas.py
  python scripts/optimizar_finalistas.py --dataset nhanes
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold


RANDOM_SEED = 42
CV_FOLDS = 3
DATASETS = ("brfss", "esdea", "share", "nhanes")
PROCESSED_DIR = Path("data/processed")
SUMMARY_PATH = PROCESSED_DIR / "finalistas_optimization_summary.csv"
STABILITY_PATH = PROCESSED_DIR / "finalistas_stability_summary.csv"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        action="append",
        help="Dataset que se optimizara. Puede repetirse. Por defecto procesa todos.",
    )
    return parser.parse_args()


def load_processed(dataset):
    dataset_dir = PROCESSED_DIR / dataset
    required = ["X_train.parquet", "X_test.parquet", "y_train.parquet", "y_test.parquet"]
    missing = [name for name in required if not (dataset_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Faltan artefactos de {dataset}: {missing}")

    X_train = pd.read_parquet(dataset_dir / "X_train.parquet")
    X_test = pd.read_parquet(dataset_dir / "X_test.parquet")
    y_train = pd.read_parquet(dataset_dir / "y_train.parquet").squeeze().astype(int)
    y_test = pd.read_parquet(dataset_dir / "y_test.parquet").squeeze().astype(int)
    return dataset_dir, X_train, X_test, y_train, y_test


def finalist_definitions():
    return {
        "LR": {
            "estimator": LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_SEED,
            ),
            "grid": {
                "C": [0.1, 1.0, 10.0],
                "class_weight": [None, "balanced"],
            },
        },
        "LightGBM": {
            "estimator": LGBMClassifier(
                class_weight="balanced",
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_SEED,
                n_jobs=1,
                verbosity=-1,
            ),
            "grid": {
                "n_estimators": [200, 400],
                "num_leaves": [15, 31],
                "learning_rate": [0.05, 0.1],
            },
        },
        "EBM": {
            "estimator": ExplainableBoostingClassifier(
                max_bins=256,
                outer_bags=4,
                validation_size=0.15,
                early_stopping_rounds=50,
                n_jobs=1,
                random_state=RANDOM_SEED,
            ),
            "grid": {
                "interactions": [1, 2, 3, 4],
                "learning_rate": [0.055, 0.065, 0.075, 0.085, 0.1],
                "max_rounds": [500],
            },
        },
    }


def grid_size(grid):
    result = 1
    for values in grid.values():
        result *= len(values)
    return result


def probability_metrics(y_true, probabilities):
    return {
        "test_roc_auc": roc_auc_score(y_true, probabilities),
        "test_avg_precision": average_precision_score(y_true, probabilities),
    }


def serialize_params(params):
    return json.dumps(params, ensure_ascii=False, sort_keys=True)


def optimize_dataset(dataset):
    dataset_dir, X_train, X_test, y_train, y_test = load_processed(dataset)
    output_dir = dataset_dir / "optimization"
    models_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print(f"  {dataset.upper()} - OPTIMIZACION ACOTADA DE FINALISTAS")
    print("=" * 72)
    print(f"  Train={X_train.shape} Test={X_test.shape} Positivos train={y_train.mean() * 100:.2f}%")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    summary_rows = []
    stability_rows = []
    cv_frames = []

    for model_name, definition in finalist_definitions().items():
        combinations = grid_size(definition["grid"])
        print(f"\n  {model_name}: {combinations} combinaciones x {CV_FOLDS} folds")
        started = perf_counter()
        search = GridSearchCV(
            estimator=definition["estimator"],
            param_grid=definition["grid"],
            scoring="roc_auc",
            cv=cv,
            refit=True,
            n_jobs=-1,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        elapsed = perf_counter() - started

        cv_results = pd.DataFrame(search.cv_results_)
        cv_results.insert(0, "dataset", dataset)
        cv_results.insert(1, "model", model_name)
        cv_frames.append(cv_results)

        repeat_probabilities = []
        repeat_metrics = []
        repeat_seconds = []
        for repeat in (1, 2):
            repeat_started = perf_counter()
            model = clone(search.best_estimator_)
            model.fit(X_train, y_train)
            probabilities = model.predict_proba(X_test)[:, 1]
            metrics = probability_metrics(y_test, probabilities)
            repeat_seconds.append(perf_counter() - repeat_started)
            repeat_probabilities.append(probabilities)
            repeat_metrics.append(metrics)
            stability_rows.append({
                "dataset": dataset,
                "model": model_name,
                "repeat": repeat,
                "random_seed": RANDOM_SEED,
                **metrics,
            })
            if repeat == 1:
                joblib.dump(model, models_dir / f"{model_name}_optimized.pkl")

        max_probability_delta = float(
            np.max(np.abs(repeat_probabilities[0] - repeat_probabilities[1]))
        )
        auc_delta = abs(repeat_metrics[0]["test_roc_auc"] - repeat_metrics[1]["test_roc_auc"])
        avg_precision_delta = abs(
            repeat_metrics[0]["test_avg_precision"] - repeat_metrics[1]["test_avg_precision"]
        )
        stable = max_probability_delta <= 1e-12
        summary_rows.append({
            "dataset": dataset,
            "model": model_name,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": X_train.shape[1],
            "cv_folds": CV_FOLDS,
            "grid_combinations": combinations,
            "cv_fits": combinations * CV_FOLDS,
            "best_cv_roc_auc": search.best_score_,
            "test_roc_auc": repeat_metrics[0]["test_roc_auc"],
            "test_avg_precision": repeat_metrics[0]["test_avg_precision"],
            "best_params": serialize_params(search.best_params_),
            "search_seconds": elapsed,
            "control_fit_seconds_mean": float(np.mean(repeat_seconds)),
            "max_probability_delta": max_probability_delta,
            "roc_auc_delta": auc_delta,
            "avg_precision_delta": avg_precision_delta,
            "stable_same_seed": stable,
        })
        print(
            f"    best_cv_auc={search.best_score_:.6f} "
            f"test_auc={repeat_metrics[0]['test_roc_auc']:.6f} "
            f"stable={stable} search={elapsed:.1f}s"
        )
        print(f"    params={serialize_params(search.best_params_)}")

    summary = pd.DataFrame(summary_rows)
    stability = pd.DataFrame(stability_rows)
    cv_results = pd.concat(cv_frames, ignore_index=True)
    summary.to_csv(output_dir / "finalistas_best_results.csv", index=False)
    stability.to_csv(output_dir / "finalistas_stability_repeats.csv", index=False)
    cv_results.to_csv(output_dir / "finalistas_grid_results.csv", index=False)
    return summary, stability


def save_global_results(summary_frames, stability_frames):
    summary = pd.concat(summary_frames, ignore_index=True)
    stability = pd.concat(stability_frames, ignore_index=True)
    processed_datasets = set(summary["dataset"])
    if SUMMARY_PATH.exists():
        previous_summary = pd.read_csv(SUMMARY_PATH)
        previous_summary = previous_summary[
            ~previous_summary["dataset"].isin(processed_datasets)
        ]
        summary = pd.concat([previous_summary, summary], ignore_index=True)
    if STABILITY_PATH.exists():
        previous_stability = pd.read_csv(STABILITY_PATH)
        previous_stability = previous_stability[
            ~previous_stability["dataset"].isin(processed_datasets)
        ]
        stability = pd.concat([previous_stability, stability], ignore_index=True)
    dataset_order = {name: index for index, name in enumerate(DATASETS)}
    summary["_dataset_order"] = summary["dataset"].map(dataset_order)
    stability["_dataset_order"] = stability["dataset"].map(dataset_order)
    summary = summary.sort_values(["_dataset_order", "model"]).drop(columns="_dataset_order")
    stability = stability.sort_values(
        ["_dataset_order", "model", "repeat"]
    ).drop(columns="_dataset_order")
    summary.to_csv(SUMMARY_PATH, index=False)
    stability.to_csv(STABILITY_PATH, index=False)
    print("\n" + "=" * 72)
    print(f"  Resumen: {SUMMARY_PATH}")
    print(f"  Estabilidad: {STABILITY_PATH}")
    print("=" * 72)


def main():
    args = parse_args()
    datasets = tuple(args.dataset) if args.dataset else DATASETS
    summaries = []
    stability = []
    for dataset in datasets:
        dataset_summary, dataset_stability = optimize_dataset(dataset)
        summaries.append(dataset_summary)
        stability.append(dataset_stability)
    save_global_results(summaries, stability)


if __name__ == "__main__":
    main()
