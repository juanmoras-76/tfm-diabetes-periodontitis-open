"""
Evalua LR, LightGBM y EBM optimizados sin ajustar el umbral sobre test.

El umbral de Youden se aprende con predicciones out-of-fold de train.
El conjunto test se utiliza una sola vez para la evaluacion final.

Uso:
  python scripts/evaluar_finalistas_robusto.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict


RANDOM_SEED = 42
CV_FOLDS = 5
BOOTSTRAP_REPEATS = 300
DATASETS = ("brfss", "esdea", "share", "nhanes")
MODELS = ("LR", "LightGBM", "EBM")
PROCESSED_DIR = Path("data/processed")
OUTPUT = PROCESSED_DIR / "finalistas_robust_evaluation.csv"


def optimal_threshold_youden(y_true, probabilities):
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    return float(thresholds[np.argmax(tpr - fpr)])


def threshold_metrics(y_true, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted).ravel()
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_intervals(y_true, probabilities):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    rng = np.random.default_rng(RANDOM_SEED)
    auc_values = []
    ap_values = []
    for _ in range(BOOTSTRAP_REPEATS):
        indices = rng.integers(0, len(y_true), len(y_true))
        sampled_y = y_true[indices]
        if np.unique(sampled_y).size < 2:
            continue
        sampled_probabilities = probabilities[indices]
        auc_values.append(roc_auc_score(sampled_y, sampled_probabilities))
        ap_values.append(average_precision_score(sampled_y, sampled_probabilities))
    return {
        "roc_auc_ci_low": float(np.percentile(auc_values, 2.5)),
        "roc_auc_ci_high": float(np.percentile(auc_values, 97.5)),
        "pr_auc_ci_low": float(np.percentile(ap_values, 2.5)),
        "pr_auc_ci_high": float(np.percentile(ap_values, 97.5)),
    }


def load_dataset(dataset):
    dataset_dir = PROCESSED_DIR / dataset
    X_train = pd.read_parquet(dataset_dir / "X_train.parquet")
    X_test = pd.read_parquet(dataset_dir / "X_test.parquet")
    y_train = pd.read_parquet(dataset_dir / "y_train.parquet").squeeze().astype(int)
    y_test = pd.read_parquet(dataset_dir / "y_test.parquet").squeeze().astype(int)
    return dataset_dir, X_train, X_test, y_train, y_test


def evaluate_model(dataset, model_name, dataset_dir, X_train, X_test, y_train, y_test):
    model_path = dataset_dir / "optimization" / "models" / f"{model_name}_optimized.pkl"
    model = joblib.load(model_path)
    if model_name == "LR":
        if not hasattr(model, "multi_class"):
            model.multi_class = "auto"
        model.set_params(n_jobs=None)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof_probabilities = cross_val_predict(
        clone(model),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    threshold = optimal_threshold_youden(y_train, oof_probabilities)
    fitted = clone(model).fit(X_train, y_train)
    test_probabilities = fitted.predict_proba(X_test)[:, 1]
    metrics = threshold_metrics(y_test, test_probabilities, threshold)
    intervals = bootstrap_intervals(y_test, test_probabilities)
    row = {
        "dataset": dataset,
        "model": model_name,
        "cv_folds": CV_FOLDS,
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "threshold_source": "train_oof_youden",
        "threshold": threshold,
        "oof_roc_auc": roc_auc_score(y_train, oof_probabilities),
        "oof_pr_auc": average_precision_score(y_train, oof_probabilities),
        "test_roc_auc": roc_auc_score(y_test, test_probabilities),
        "test_pr_auc": average_precision_score(y_test, test_probabilities),
        **intervals,
        **metrics,
    }
    print(
        f"  {dataset.upper():6} {model_name:8} "
        f"threshold={threshold:.4f} test_auc={row['test_roc_auc']:.4f} "
        f"pr_auc={row['test_pr_auc']:.4f} f1={row['f1']:.4f}"
    )
    return row


def main():
    rows = []
    print("\nEVALUACION FINAL ROBUSTA DE MODELOS OPTIMIZADOS")
    print("Umbral: Youden sobre predicciones out-of-fold de train\n")
    for dataset in DATASETS:
        dataset_dir, X_train, X_test, y_train, y_test = load_dataset(dataset)
        for model_name in MODELS:
            rows.append(
                evaluate_model(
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
    results.to_csv(OUTPUT, index=False)
    print(f"\nResultados: {OUTPUT}")


if __name__ == "__main__":
    main()
