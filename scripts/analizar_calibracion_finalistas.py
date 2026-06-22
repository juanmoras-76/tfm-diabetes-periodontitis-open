"""
Analiza la calibracion de LR, LightGBM y EBM optimizados.

Compara probabilidades originales, Platt scaling e isotonic regression.
El metodo recomendado se elige mediante Brier score out-of-fold en train.

Uso:
  python scripts/analizar_calibracion_finalistas.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict


RANDOM_SEED = 42
SELECTION_CV_FOLDS = 3
FINAL_CALIBRATION_CV_FOLDS = 5
CALIBRATION_BINS = 10
DATASETS = ("brfss", "esdea", "share", "nhanes")
MODELS = ("LR", "LightGBM", "EBM")
METHODS = ("raw", "sigmoid", "isotonic")
METHOD_LABELS = {
    "raw": "Sin recalibrar",
    "sigmoid": "Platt scaling",
    "isotonic": "Regresión isotónica",
}
COLORS = {
    "raw": "#4C78A8",
    "sigmoid": "#F58518",
    "isotonic": "#54A24B",
}
PROCESSED_DIR = Path("data/processed")
RESULTS_OUTPUT = PROCESSED_DIR / "finalistas_calibration_results.csv"
SUMMARY_OUTPUT = PROCESSED_DIR / "finalistas_calibration_selected.csv"


def make_estimator(base_model, method, calibration_folds):
    if method == "raw":
        return clone(base_model)
    return CalibratedClassifierCV(
        estimator=clone(base_model),
        method=method,
        cv=calibration_folds,
        n_jobs=1,
    )


def expected_calibration_error(y_true, probabilities, bins=CALIBRATION_BINS):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper == 1.0:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        if not mask.any():
            continue
        observed = y_true[mask].mean()
        predicted = probabilities[mask].mean()
        ece += mask.mean() * abs(observed - predicted)
    return float(ece)


def probability_metrics(y_true, probabilities):
    return {
        "brier_score": brier_score_loss(y_true, probabilities),
        "ece": expected_calibration_error(y_true, probabilities),
        "log_loss": log_loss(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
    }


def load_dataset(dataset):
    dataset_dir = PROCESSED_DIR / dataset
    X_train = pd.read_parquet(dataset_dir / "X_train.parquet")
    X_test = pd.read_parquet(dataset_dir / "X_test.parquet")
    y_train = pd.read_parquet(dataset_dir / "y_train.parquet").squeeze().astype(int)
    y_test = pd.read_parquet(dataset_dir / "y_test.parquet").squeeze().astype(int)
    return dataset_dir, X_train, X_test, y_train, y_test


def plot_curves(dataset, model_name, y_test, probabilities_by_method, output_dir):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Calibración perfecta")
    for method, probabilities in probabilities_by_method.items():
        observed, predicted = calibration_curve(
            y_test,
            probabilities,
            n_bins=CALIBRATION_BINS,
            strategy="quantile",
        )
        ax.plot(
            predicted,
            observed,
            marker="o",
            linewidth=1.8,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
    ax.set_title(f"{dataset.upper()} - {model_name}")
    ax.set_xlabel("Probabilidad predicha media")
    ax.set_ylabel("Frecuencia observada")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_calibration_curve.png", dpi=180)
    plt.close(fig)


def analyze_model(dataset, model_name, dataset_dir, X_train, X_test, y_train, y_test):
    model_path = dataset_dir / "optimization" / "models" / f"{model_name}_optimized.pkl"
    base_model = joblib.load(model_path)
    if model_name == "LR":
        if not hasattr(base_model, "multi_class"):
            base_model.multi_class = "auto"
        base_model.set_params(n_jobs=None)
    output_dir = dataset_dir / "calibration"
    models_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    outer_cv = StratifiedKFold(
        n_splits=SELECTION_CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    rows = []
    fitted_estimators = {}
    probabilities_by_method = {}
    for method in METHODS:
        selection_estimator = make_estimator(
            base_model,
            method,
            calibration_folds=SELECTION_CV_FOLDS,
        )
        oof_probabilities = cross_val_predict(
            selection_estimator,
            X_train,
            y_train,
            cv=outer_cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        train_oof_brier = brier_score_loss(y_train, oof_probabilities)

        final_estimator = make_estimator(
            base_model,
            method,
            calibration_folds=FINAL_CALIBRATION_CV_FOLDS,
        )
        final_estimator.fit(X_train, y_train)
        test_probabilities = final_estimator.predict_proba(X_test)[:, 1]
        test_metrics = probability_metrics(y_test, test_probabilities)
        fitted_estimators[method] = final_estimator
        probabilities_by_method[method] = test_probabilities
        rows.append({
            "dataset": dataset,
            "model": model_name,
            "method": method,
            "method_label": METHOD_LABELS[method],
            "selection_cv_folds": SELECTION_CV_FOLDS,
            "final_calibration_cv_folds": FINAL_CALIBRATION_CV_FOLDS,
            "train_oof_brier": train_oof_brier,
            **{f"test_{key}": value for key, value in test_metrics.items()},
        })

    best_method = min(rows, key=lambda row: row["train_oof_brier"])["method"]
    for row in rows:
        row["selected_by_train_oof"] = row["method"] == best_method
    joblib.dump(
        fitted_estimators[best_method],
        models_dir / f"{model_name}_{best_method}_selected.pkl",
    )
    plot_curves(dataset, model_name, y_test, probabilities_by_method, output_dir)
    selected = next(row for row in rows if row["method"] == best_method)
    print(
        f"  {dataset.upper():6} {model_name:8} selected={METHOD_LABELS[best_method]:20} "
        f"train_oof_brier={selected['train_oof_brier']:.5f} "
        f"test_brier={selected['test_brier_score']:.5f}"
    )
    return rows


def main():
    rows = []
    print("\nANALISIS DE CALIBRACION DE MODELOS FINALISTAS")
    print("Seleccion: menor Brier score out-of-fold en train\n")
    for dataset in DATASETS:
        dataset_dir, X_train, X_test, y_train, y_test = load_dataset(dataset)
        for model_name in MODELS:
            rows.extend(
                analyze_model(
                    dataset,
                    model_name,
                    dataset_dir,
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                )
            )
    results = pd.DataFrame(rows)
    selected = results[results["selected_by_train_oof"]].copy()
    results.to_csv(RESULTS_OUTPUT, index=False)
    selected.to_csv(SUMMARY_OUTPUT, index=False)
    print(f"\nResultados completos: {RESULTS_OUTPUT}")
    print(f"Metodos seleccionados: {SUMMARY_OUTPUT}")


if __name__ == "__main__":
    main()
