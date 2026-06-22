"""
Evalua el impacto del bloque oral o periodontal usando el mejor modelo por dataset.

Para cada dataset se selecciona el modelo finalista con mayor test_roc_auc segun
finalistas_robust_evaluation.csv. Compara los mismos registros y el mismo algoritmo
con y sin el bloque adicional.
BRFSS se documenta como no evaluable si sus variables orales no estan disponibles.

Uso:
  python scripts/evaluar_impacto_salud_oral.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict


RANDOM_SEED = 42
CV_FOLDS = 5
BOOTSTRAP_REPEATS = 500
PROCESSED_DIR = Path("data/processed")
OUTPUT = PROCESSED_DIR / "oral_health_impact_results.csv"
DETAIL_OUTPUT = PROCESSED_DIR / "oral_health_impact_scenarios.csv"
ROBUST_EVAL = PROCESSED_DIR / "finalistas_robust_evaluation.csv"

BLOCKS = {
    "brfss": {
        "type": "Sin bloque oral disponible en el escenario activo",
        "vars": [],
    },
    "esdea": {
        "type": "Proxy oral autorreferido",
        "vars": ["C4", "I14", "I17_2", "I17_4", "I17_5", "I17_7"],
    },
    "share": {
        "type": "Proxy de atención dental",
        "vars": ["dentist_12m"],
    },
    "nhanes": {
        "type": "Medición periodontal clínica directa",
        "vars": [
            "PERIO_PD_MEAN", "PERIO_PD_MAX", "PERIO_LA_MEAN",
            "PERIO_LA_MAX", "PERIO_MODERATE", "PERIO_SEVERE",
        ],
    },
}


def optimal_threshold_youden(y_true, probabilities):
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    return float(thresholds[np.argmax(tpr - fpr)])


def bootstrap_delta(y_true, probabilities_without, probabilities_with, metric):
    y_true = np.asarray(y_true)
    probabilities_without = np.asarray(probabilities_without)
    probabilities_with = np.asarray(probabilities_with)
    rng = np.random.default_rng(RANDOM_SEED)
    deltas = []
    for _ in range(BOOTSTRAP_REPEATS):
        indices = rng.integers(0, len(y_true), len(y_true))
        sampled_y = y_true[indices]
        if np.unique(sampled_y).size < 2:
            continue
        deltas.append(
            metric(sampled_y, probabilities_with[indices])
            - metric(sampled_y, probabilities_without[indices])
        )
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def fit_scenario(model, X_train, X_test, y_train, y_test):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof_probabilities = cross_val_predict(
        clone(model), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold = optimal_threshold_youden(y_train, oof_probabilities)
    fitted = clone(model).fit(X_train, y_train)
    probabilities = fitted.predict_proba(X_test)[:, 1]
    predicted = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "brier_score": brier_score_loss(y_test, probabilities),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "probabilities": probabilities,
    }


def evaluate_dataset(dataset, definition, model_name):
    dataset_dir = PROCESSED_DIR / dataset
    X_train = pd.read_parquet(dataset_dir / "X_train.parquet")
    X_test = pd.read_parquet(dataset_dir / "X_test.parquet")
    y_train = pd.read_parquet(dataset_dir / "y_train.parquet").squeeze().astype(int)
    y_test = pd.read_parquet(dataset_dir / "y_test.parquet").squeeze().astype(int)
    available = [column for column in definition["vars"] if column in X_train.columns]
    missing = [column for column in definition["vars"] if column not in X_train.columns]
    if not available:
        print(f"  {dataset.upper():6} no evaluable: bloque oral no disponible")
        return {
            "dataset": dataset,
            "model_name": model_name,
            "block_type": definition["type"],
            "status": "not_evaluable",
            "available_vars": "",
            "missing_vars": ", ".join(missing),
        }, []

    without_columns = [column for column in X_train.columns if column not in available]
    model = joblib.load(dataset_dir / f"optimization/models/{model_name}_optimized.pkl")
    without = fit_scenario(model, X_train[without_columns], X_test[without_columns], y_train, y_test)
    with_oral = fit_scenario(model, X_train, X_test, y_train, y_test)
    delta_auc = with_oral["roc_auc"] - without["roc_auc"]
    delta_pr_auc = with_oral["pr_auc"] - without["pr_auc"]
    delta_brier = with_oral["brier_score"] - without["brier_score"]
    delta_f1 = with_oral["f1"] - without["f1"]
    auc_ci = bootstrap_delta(y_test, without["probabilities"], with_oral["probabilities"], roc_auc_score)
    pr_ci = bootstrap_delta(y_test, without["probabilities"], with_oral["probabilities"], average_precision_score)
    brier_ci = bootstrap_delta(y_test, without["probabilities"], with_oral["probabilities"], brier_score_loss)
    row = {
        "dataset": dataset,
        "model_name": model_name,
        "block_type": definition["type"],
        "status": "evaluated",
        "available_vars": ", ".join(available),
        "missing_vars": ", ".join(missing),
        "n_oral_vars": len(available),
        "delta_roc_auc": delta_auc,
        "delta_roc_auc_ci_low": auc_ci[0],
        "delta_roc_auc_ci_high": auc_ci[1],
        "delta_pr_auc": delta_pr_auc,
        "delta_pr_auc_ci_low": pr_ci[0],
        "delta_pr_auc_ci_high": pr_ci[1],
        "delta_brier_score": delta_brier,
        "delta_brier_ci_low": brier_ci[0],
        "delta_brier_ci_high": brier_ci[1],
        "delta_f1": delta_f1,
        "roc_auc_improvement_significant": auc_ci[0] > 0 or auc_ci[1] < 0,
    }
    details = []
    for name, metrics in [("sin_bloque_oral", without), ("con_bloque_oral", with_oral)]:
        details.append({
            "dataset": dataset,
            "model_name": model_name,
            "scenario": name,
            "block_type": definition["type"],
            "n_features": len(without_columns) if name == "sin_bloque_oral" else X_train.shape[1],
            "threshold_train_oof": metrics["threshold"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "brier_score": metrics["brier_score"],
            "f1": metrics["f1"],
        })
    print(f"  {dataset.upper():6} model={model_name} vars={len(available)} delta_auc={delta_auc:+.5f} CI=[{auc_ci[0]:+.5f}; {auc_ci[1]:+.5f}]")
    return row, details


def best_models_by_dataset():
    df = pd.read_csv(ROBUST_EVAL)
    return df.loc[df.groupby("dataset")["test_roc_auc"].idxmax()].set_index("dataset")["model"].to_dict()


def main():
    best_models = best_models_by_dataset()
    print("\nIMPACTO DEL BLOQUE ORAL O PERIODONTAL - MEJOR MODELO POR DATASET\n")
    for ds, model in best_models.items():
        print(f"  {ds.upper():6} -> {model}")
    print()
    results = []
    details = []
    for dataset, definition in BLOCKS.items():
        model_name = best_models.get(dataset, "LightGBM")
        row, dataset_details = evaluate_dataset(dataset, definition, model_name)
        results.append(row)
        details.extend(dataset_details)
    pd.DataFrame(results).to_csv(OUTPUT, index=False)
    pd.DataFrame(details).to_csv(DETAIL_OUTPUT, index=False)
    print(f"\nResultados: {OUTPUT}")
    print(f"Escenarios: {DETAIL_OUTPUT}")


if __name__ == "__main__":
    main()
