"""
nhanes_periodontitis_incremental_ebm.py
=======================================

Entrena EBM para predecir periodontitis moderada/grave en NHANES.

El analisis es incremental por bloques. El bloque diferencial es diabetes:
se compara el rendimiento antes y despues de introducir DIABETES_STATUS.

Uso:
  python src/nhanes/experimentos/predecir_periodontitis/nhanes_periodontitis_incremental_ebm.py
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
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
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[4]
INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "nhanes_predecir_periodontitis"
OUTPUT_DIR = INPUT_DIR
PLOTS_DIR = OUTPUT_DIR / "plots"
MODELS_DIR = OUTPUT_DIR / "models"

RANDOM_SEED = 42
CV_FOLDS = 3

BLOCKS = [
    {
        "name": "01_sociodemografia",
        "label": "Sociodemografia + BMI",
        "vars": [
            "RIDAGEYR",
            "RIAGENDR",
            "DMDEDUC2",
            "INDFMPIR",
            "BMXBMI",
            "BMXWAIST",
            "HUQ010",
        ],
    },
    {
        "name": "02_estilo_vida",
        "label": "+ Estilo de vida",
        "vars": [
            "SMK_STATUS",
            "ALQ101",
            "ALQ130",
            "PAQ650",
            "PAQ665",
            "PAD680",
            "SLD010H",
        ],
    },
    {
        "name": "03_comorbilidades",
        "label": "+ Comorbilidades/riesgo",
        "vars": [
            "BPQ020",
            "BPQ080",
            "MCQ010",
            "MCQ160E",
            "MCQ160A",
            "MCQ160L",
            "DEPRESSION",
            "MCQ300C",
            "WHQ030_SP",
            "WHQ030_BP",
        ],
    },
    {
        "name": "04_medicacion",
        "label": "+ Medicacion",
        "vars": ["BPQ050A", "BPQ100D"],
    },
    {
        "name": "05_diabetes",
        "label": "+ Diabetes",
        "vars": ["DIABETES_STATUS"],
    },
    {
        "name": "06_mediciones_clinicas",
        "label": "+ Mediciones clinicas",
        "vars": ["BPXSY1", "LBXTC"],
    },
]


def step(number: int, text: str) -> None:
    print(f"\n{'-' * 70}\n  ETAPA {number}: {text}\n{'-' * 70}", flush=True)


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict]:
    step(1, "Carga de datos procesados")
    required = ["X_train.parquet", "X_test.parquet", "y_train.parquet", "y_test.parquet"]
    missing = [name for name in required if not (INPUT_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Faltan artefactos en {INPUT_DIR}: {missing}\n"
            "Ejecuta primero nhanes_periodontitis_pipeline.py"
        )

    X_train = pd.read_parquet(INPUT_DIR / "X_train.parquet")
    X_test = pd.read_parquet(INPUT_DIR / "X_test.parquet")
    y_train = pd.read_parquet(INPUT_DIR / "y_train.parquet").squeeze().astype(int)
    y_test = pd.read_parquet(INPUT_DIR / "y_test.parquet").squeeze().astype(int)
    metadata = {}
    if (INPUT_DIR / "metadata.json").exists():
        with open(INPUT_DIR / "metadata.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)

    print(f"  X_train: {X_train.shape}")
    print(f"  X_test : {X_test.shape}")
    print(f"  Positivos train: {y_train.mean() * 100:.1f}%")
    print(f"  Positivos test : {y_test.mean() * 100:.1f}%")
    return X_train, X_test, y_train, y_test, metadata


def scenario_definitions(columns: pd.Index) -> list[dict]:
    scenarios = []
    active_vars: list[str] = []
    for block in BLOCKS:
        available = [var for var in block["vars"] if var in columns]
        missing = [var for var in block["vars"] if var not in columns]
        active_vars = active_vars + available
        scenarios.append(
            {
                "scenario": block["name"],
                "scenario_label": block["label"],
                "vars": active_vars.copy(),
                "added_vars": available,
                "missing_added_vars": missing,
            }
        )
    return scenarios


def make_ebm() -> ExplainableBoostingClassifier:
    return ExplainableBoostingClassifier(
        interactions=3,
        learning_rate=0.055,
        max_rounds=500,
        max_bins=256,
        max_interaction_bins=32,
        outer_bags=4,
        early_stopping_rounds=50,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


def optimal_threshold_youden(y_true: pd.Series, y_prob: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return float(thresholds[np.argmax(tpr - fpr)])


def oof_predictions(model: ExplainableBoostingClassifier, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    probs = np.zeros(len(y), dtype=float)
    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        fold_model = clone(model)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probs[valid_idx] = fold_model.predict_proba(X.iloc[valid_idx])[:, 1]
        print(f"    fold {fold}/{CV_FOLDS} completado", flush=True)
    return probs


def evaluate_scenario(
    scenario: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[dict, ExplainableBoostingClassifier, dict]:
    vars_ = scenario["vars"]
    X_tr = X_train[vars_]
    X_te = X_test[vars_]

    print(f"\n  Escenario: {scenario['scenario_label']} ({len(vars_)} variables)")
    print(f"  Anade: {scenario['added_vars']}")

    base_model = make_ebm()
    train_oof = oof_predictions(base_model, X_tr, y_train)
    threshold = optimal_threshold_youden(y_train, train_oof)
    auc_oof = roc_auc_score(y_train, train_oof)
    ap_oof = average_precision_score(y_train, train_oof)

    model = make_ebm()
    model.fit(X_tr, y_train)
    test_prob = model.predict_proba(X_te)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()
    fpr, tpr, _ = roc_curve(y_test, test_prob)

    result = {
        "scenario": scenario["scenario"],
        "scenario_label": scenario["scenario_label"],
        "n_features": len(vars_),
        "added_vars": ", ".join(scenario["added_vars"]),
        "missing_added_vars": ", ".join(scenario["missing_added_vars"]),
        "Threshold Youden": threshold,
        "ROC-AUC OOF": auc_oof,
        "PR-AUC OOF": ap_oof,
        "ROC-AUC": roc_auc_score(y_test, test_prob),
        "PR-AUC": average_precision_score(y_test, test_prob),
        "F1": f1_score(y_test, test_pred, zero_division=0),
        "Sensitivity": recall_score(y_test, test_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "Precision": precision_score(y_test, test_pred, zero_division=0),
        "Accuracy": accuracy_score(y_test, test_pred),
    }
    curve = {"fpr": fpr, "tpr": tpr, "prob": test_prob}

    print(
        f"  AUC-test={result['ROC-AUC']:.4f} | PR-AUC={result['PR-AUC']:.4f} | "
        f"F1={result['F1']:.4f} | Sens={result['Sensitivity']:.4f} | "
        f"Espec={result['Specificity']:.4f}"
    )
    return result, model, curve


def save_term_importances(model: ExplainableBoostingClassifier, scenario_name: str) -> None:
    if not hasattr(model, "term_importances") or not hasattr(model, "term_names_"):
        return

    values = model.term_importances()
    imp = pd.DataFrame(
        {
            "term": list(model.term_names_),
            "importance": values,
        }
    ).sort_values("importance", ascending=False)
    imp.to_csv(OUTPUT_DIR / f"{scenario_name}_ebm_term_importances.csv", index=False)

    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#c84b31" if "DIABETES_STATUS" in term else "#2c7fb8" for term in top["term"]]
    ax.barh(top["term"], top["importance"], color=colors)
    ax.set_xlabel("Importancia EBM")
    ax.set_title("NHANES - prediccion de periodontitis - EBM")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / f"{scenario_name}_term_importances.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_plots(results: pd.DataFrame, curves: dict[str, dict]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(results["scenario_label"], results["ROC-AUC"], marker="o", linewidth=2.0, color="#1b7837")
    ax.axvline(4, color="#c84b31", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.text(4.05, results["ROC-AUC"].min(), "bloque diabetes", color="#c84b31", va="bottom")
    ax.set_ylabel("ROC-AUC")
    ax.set_xlabel("Escenario incremental")
    ax.set_title("NHANES - EBM - prediccion de periodontitis por bloques")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "incremental_auc_by_scenario.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for _, row in results.iterrows():
        curve = curves[row["scenario"]]
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            linewidth=1.7,
            label=f"{row['scenario_label']} (AUC={row['ROC-AUC']:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Aleatorio")
    ax.set_xlabel("1 - Especificidad")
    ax.set_ylabel("Sensibilidad")
    ax.set_title("Curvas ROC - EBM - periodontitis")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_by_scenario.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_report(results: pd.DataFrame, metadata: dict) -> None:
    diabetes_delta = None
    if {"04_medicacion", "05_diabetes"}.issubset(set(results["scenario"])):
        before = results.loc[results["scenario"] == "04_medicacion"].iloc[0]
        after = results.loc[results["scenario"] == "05_diabetes"].iloc[0]
        diabetes_delta = {
            "ROC-AUC": after["ROC-AUC"] - before["ROC-AUC"],
            "PR-AUC": after["PR-AUC"] - before["PR-AUC"],
            "F1": after["F1"] - before["F1"],
        }

    lines = [
        "NHANES - EBM - PREDICCION DE PERIODONTITIS",
        "=" * 78,
        "",
        "Target: periodontitis moderada o grave (PERIO_MODERATE=1 o PERIO_SEVERE=1).",
        "Bloque diabetes: DIABETES_STATUS = DIQ010=1 o LBXGH>=6.5.",
        "Nota: las variables periodontales usadas para derivar el target no se usan como predictores.",
        "",
        f"Train: {metadata.get('n_train', 'NA')} | Test: {metadata.get('n_test', 'NA')}",
        f"Prevalencia train: {metadata.get('positive_rate_train', 0) * 100:.2f}%",
        f"Prevalencia test : {metadata.get('positive_rate_test', 0) * 100:.2f}%",
        f"Modelo: EBM | OOF folds para umbral de Youden: {CV_FOLDS}",
        "",
        results.to_string(index=False),
        "",
    ]
    if diabetes_delta is not None:
        lines.extend(
            [
                "Impacto puntual de anadir el bloque diabetes frente al escenario previo:",
                f"  Delta ROC-AUC: {diabetes_delta['ROC-AUC']:+.4f}",
                f"  Delta PR-AUC : {diabetes_delta['PR-AUC']:+.4f}",
                f"  Delta F1     : {diabetes_delta['F1']:+.4f}",
                "",
            ]
        )

    with open(OUTPUT_DIR / "incremental_ebm_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    os.chdir(PROJECT_ROOT)
    print("\n" + "=" * 78)
    print("  NHANES - EBM INCREMENTAL PARA PREDECIR PERIODONTITIS")
    print("=" * 78)

    X_train, X_test, y_train, y_test, metadata = load_processed()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    scenarios = scenario_definitions(X_train.columns)
    results = []
    curves: dict[str, dict] = {}
    final_model = None
    final_scenario = None

    step(2, "Entrenamiento incremental EBM")
    for scenario in scenarios:
        result, model, curve = evaluate_scenario(scenario, X_train, X_test, y_train, y_test)
        results.append(result)
        curves[scenario["scenario"]] = curve
        joblib.dump(model, MODELS_DIR / f"{scenario['scenario']}_EBM.pkl")
        final_model = model
        final_scenario = scenario["scenario"]

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "incremental_ebm_results.csv", index=False)

    step(3, "Graficos e informe")
    make_plots(results_df, curves)
    if final_model is not None and final_scenario is not None:
        save_term_importances(final_model, final_scenario)
    save_report(results_df, metadata)

    print("\n" + "=" * 78)
    print("  RESULTADOS")
    print("=" * 78)
    print(
        results_df[
            [
                "scenario_label",
                "n_features",
                "ROC-AUC",
                "PR-AUC",
                "F1",
                "Sensitivity",
                "Specificity",
            ]
        ].to_string(index=False)
    )
    print(f"\n  Salidas: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
