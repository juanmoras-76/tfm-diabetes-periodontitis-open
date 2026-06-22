"""
nhanes_ebm_periodontales_posiciones.py
======================================
Experimento NHANES: evalua solo EBM colocando el bloque periodontal como
primer bloque, segundo, tercero, etc.

Diseno deliberadamente ligero: entrena 6 modelos nuevos, uno por posicion
de insercion, mas una referencia sin periodontales para la posicion final.
No modifica documentos Word ni escenarios oficiales.

Salidas: data/processed/nhanes/ebm_periodontales_posiciones/
  - ebm_periodontales_posiciones_results.csv
  - ebm_periodontales_posiciones_report.txt
  - plots/auc_by_position.png
  - plots/delta_vs_previous_by_position.png

Uso:
  python src/nhanes/nhanes_ebm_periodontales_posiciones.py
"""

import os
import warnings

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

INPUT_DIR = "data/processed/nhanes"
OUTPUT_DIR = "data/processed/nhanes/ebm_periodontales_posiciones"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
MAIN_RESULTS = "data/processed/nhanes/incremental_modelos_results.csv"

RANDOM_SEED = 42
CV_FOLDS = 5

BASE_BLOCKS = [
    {
        "name": "sociodemografia",
        "label": "Sociodemografia + BMI",
        "vars": [
            "RIDAGEYR", "RIAGENDR", "DMDEDUC2", "INDFMPIR",
            "BMXBMI", "BMXWAIST", "HUQ010",
        ],
        "official_scenario": "01_sociodemografia",
    },
    {
        "name": "estilo_vida",
        "label": "+ Estilo de vida",
        "vars": [
            "SMK_STATUS", "ALQ101", "ALQ130",
            "PAQ650", "PAQ665", "PAD680", "SLD010H",
        ],
        "official_scenario": "02_estilo_vida",
    },
    {
        "name": "comorbilidades",
        "label": "+ Comorbilidades/riesgo",
        "vars": [
            "BPQ020", "BPQ080", "MCQ010", "MCQ160E", "MCQ160A",
            "MCQ160L", "MCQ300C", "WHQ030_SP", "WHQ030_BP",
        ],
        "official_scenario": "03_comorbilidades",
    },
    {
        "name": "medicacion",
        "label": "+ Medicacion",
        "vars": ["BPQ050A", "BPQ100D"],
        "official_scenario": "04_medicacion",
    },
]

PERIODONTALES = {
    "name": "periodontales",
    "label": "+ Periodontales",
    "vars": [
        "PERIO_PD_MEAN", "PERIO_PD_MAX",
        "PERIO_LA_MEAN", "PERIO_LA_MAX",
        "PERIO_MODERATE", "PERIO_SEVERE",
    ],
}

POSITION_LABELS = {
    0: "1. Periodontales primero",
    1: "2. Periodontales segundo",
    2: "3. Periodontales tercero",
    3: "4. Periodontales cuarto",
    4: "5. Periodontales quinto",
}


def step(n, text):
    print(f'\n{"-" * 60}\n  ETAPA {n}: {text}\n{"-" * 60}')


def load_processed():
    step(1, "Carga de NHANES preprocesado")
    required = ["X_train.parquet", "X_test.parquet", "y_train.parquet", "y_test.parquet"]
    missing = [f for f in required if not os.path.exists(os.path.join(INPUT_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f"Faltan artefactos en {INPUT_DIR}: {missing}\n"
            "Ejecuta primero el pipeline principal de NHANES."
        )

    X_train = pd.read_parquet(os.path.join(INPUT_DIR, "X_train.parquet"))
    X_test = pd.read_parquet(os.path.join(INPUT_DIR, "X_test.parquet"))
    y_train = pd.read_parquet(os.path.join(INPUT_DIR, "y_train.parquet")).squeeze()
    y_test = pd.read_parquet(os.path.join(INPUT_DIR, "y_test.parquet")).squeeze()

    print(f"  X_train: {X_train.shape}")
    print(f"  X_test : {X_test.shape}")
    print(f"  Positivos train: {y_train.mean() * 100:.1f}%")
    return X_train, X_test, y_train.astype(int), y_test.astype(int)


def define_ebm():
    return ExplainableBoostingClassifier(
        interactions=3,
        max_bins=256,
        max_interaction_bins=32,
        outer_bags=4,
        max_rounds=500,
        learning_rate=0.055,
        early_stopping_rounds=50,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


def available_vars(blocks, columns):
    requested = [var for block in blocks for var in block["vars"]]
    return [var for var in requested if var in columns], [var for var in requested if var not in columns]


def insertion_scenarios(columns):
    scenarios = []
    for position in range(len(BASE_BLOCKS) + 1):
        previous_blocks = BASE_BLOCKS[:position]
        blocks = previous_blocks + [PERIODONTALES]
        selected, missing = available_vars(blocks, columns)
        previous_official = previous_blocks[-1]["official_scenario"] if previous_blocks else None
        scenarios.append({
            "insertion_position": position + 1,
            "insertion_label": POSITION_LABELS[position],
            "scenario": f"{position + 1:02d}_periodontales",
            "scenario_label": f"{POSITION_LABELS[position]}",
            "previous_blocks": " + ".join(block["name"] for block in previous_blocks) or "ninguno",
            "previous_official_scenario": previous_official,
            "vars": selected,
            "missing_vars": missing,
            "n_features": len(selected),
        })
    return scenarios


def reference_no_periodontal_scenario(columns):
    selected, missing = available_vars(BASE_BLOCKS, columns)
    return {
        "scenario": "referencia_sin_periodontales",
        "label": "Referencia sin periodontales",
        "blocks": " + ".join(block["name"] for block in BASE_BLOCKS),
        "vars": selected,
        "missing_vars": missing,
        "n_features": len(selected),
    }


def previous_auc_lookup():
    if not os.path.exists(MAIN_RESULTS):
        return {}
    df = pd.read_csv(MAIN_RESULTS)
    df = df[(df["model"] == "EBM")]
    return dict(zip(df["scenario"], df["ROC-AUC"]))


def evaluate_ebm_scenario(X_train, X_test, y_train, y_test, selected, cv):
    X_train_s = X_train[selected]
    X_test_s = X_test[selected]
    model = define_ebm()
    cv_scores = cv_scores_and_threshold(model, X_train_s, y_train, cv)
    model.fit(X_train_s, y_train)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    metrics = classification_metrics(y_test, y_prob, cv_scores["threshold"])
    return cv_scores, metrics


def optimal_threshold_youden(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return float(thresholds[np.argmax(tpr - fpr)])


def cv_scores_and_threshold(model, X_train, y_train, cv):
    oof_prob = np.zeros(len(y_train), dtype=float)
    fold_auc = []
    fold_ap = []
    fold_f1 = []

    for train_idx, val_idx in cv.split(X_train, y_train):
        fold_model = clone(model)
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]

        fold_model.fit(X_tr, y_tr)
        val_prob = fold_model.predict_proba(X_val)[:, 1]
        oof_prob[val_idx] = val_prob
        fold_auc.append(roc_auc_score(y_val, val_prob))
        fold_ap.append(average_precision_score(y_val, val_prob))
        fold_f1.append(f1_score(y_val, (val_prob >= 0.5).astype(int), zero_division=0))

    threshold = optimal_threshold_youden(y_train, oof_prob)
    return {
        "cv_auc_mean": float(np.mean(fold_auc)),
        "cv_auc_std": float(np.std(fold_auc)),
        "cv_avg_precision_mean": float(np.mean(fold_ap)),
        "cv_f1_mean": float(np.mean(fold_f1)),
        "threshold": threshold,
    }


def classification_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "Avg Precision": average_precision_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Threshold Youden": threshold,
        "threshold_source": "train_oof_youden",
    }


def evaluate_positions(X_train, X_test, y_train, y_test):
    step(2, "EBM: posiciones del bloque periodontal y referencia final")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    previous_auc = previous_auc_lookup()
    rows = []
    reference = reference_no_periodontal_scenario(X_train.columns)

    print(
        f'\n  -> {reference["label"]}: {reference["n_features"]} features '
        "(todos los bloques no periodontales)"
    )
    reference_cv, reference_metrics = evaluate_ebm_scenario(
        X_train,
        X_test,
        y_train,
        y_test,
        reference["vars"],
        cv,
    )
    reference_path = os.path.join(OUTPUT_DIR, "ebm_referencia_sin_periodontales.csv")
    pd.DataFrame([{
        "model": "EBM",
        "scenario": reference["scenario"],
        "label": reference["label"],
        "blocks": reference["blocks"],
        "n_features": reference["n_features"],
        "missing_vars": ", ".join(reference["missing_vars"]),
        "cv_auc_mean": reference_cv["cv_auc_mean"],
        "cv_auc_std": reference_cv["cv_auc_std"],
        "cv_avg_precision_mean": reference_cv["cv_avg_precision_mean"],
        "cv_f1_mean": reference_cv["cv_f1_mean"],
        **reference_metrics,
    }]).to_csv(reference_path, index=False)
    print(
        f'     CV-AUC={reference_cv["cv_auc_mean"]:.4f} '
        f'Test-AUC={reference_metrics["ROC-AUC"]:.4f} '
        f'F1={reference_metrics["F1"]:.4f}'
    )

    for scenario in insertion_scenarios(X_train.columns):
        selected = scenario["vars"]

        print(f'\n  -> {scenario["insertion_label"]}: {len(selected)} features')
        cv_scores, metrics = evaluate_ebm_scenario(
            X_train,
            X_test,
            y_train,
            y_test,
            selected,
            cv,
        )

        baseline_key = scenario["previous_official_scenario"]
        if scenario["insertion_position"] == len(BASE_BLOCKS) + 1:
            reference_scenario = reference["scenario"]
            reference_label = reference["label"]
            auc_before = reference_metrics["ROC-AUC"]
        else:
            reference_scenario = baseline_key or ""
            reference_label = baseline_key or ""
            auc_before = previous_auc.get(baseline_key, np.nan)
        delta_vs_reference = metrics["ROC-AUC"] - auc_before if not pd.isna(auc_before) else np.nan

        row = {
            "model": "EBM",
            "insertion_position": scenario["insertion_position"],
            "insertion_label": scenario["insertion_label"],
            "scenario": scenario["scenario"],
            "previous_blocks": scenario["previous_blocks"],
            "previous_official_scenario": baseline_key or "",
            "n_features": scenario["n_features"],
            "missing_vars": ", ".join(scenario["missing_vars"]),
            "auc_previous_official_ebm": auc_before,
            "delta_auc_vs_previous_official": delta_vs_reference,
            "reference_scenario": reference_scenario,
            "reference_label": reference_label,
            "reference_auc_ebm": auc_before,
            "delta_auc_vs_reference": delta_vs_reference,
            "cv_auc_mean": cv_scores["cv_auc_mean"],
            "cv_auc_std": cv_scores["cv_auc_std"],
            "cv_avg_precision_mean": cv_scores["cv_avg_precision_mean"],
            "cv_f1_mean": cv_scores["cv_f1_mean"],
        }
        row.update(metrics)
        rows.append(row)

        delta_txt = "" if pd.isna(delta_vs_reference) else f" Delta={delta_vs_reference:+.4f}"
        print(
            f'     CV-AUC={row["cv_auc_mean"]:.4f} '
            f'Test-AUC={metrics["ROC-AUC"]:.4f} F1={metrics["F1"]:.4f}{delta_txt}',
            flush=True,
        )

    results = pd.DataFrame(rows)
    results_path = os.path.join(OUTPUT_DIR, "ebm_periodontales_posiciones_results.csv")
    results.to_csv(results_path, index=False)
    print(f"\n  Resultados guardados: {results_path}")
    return results


def make_plots(results):
    step(3, "Graficos experimentales")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(results["insertion_label"], results["ROC-AUC"], marker="o", linewidth=2.0)
    ax.set_ylabel("ROC-AUC en test")
    ax.set_title("NHANES EBM - AUC al insertar periodontales en cada posicion")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "auc_by_position.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {path}")

    delta_col = (
        "delta_auc_vs_reference"
        if "delta_auc_vs_reference" in results.columns
        else "delta_auc_vs_previous_official"
    )
    delta = results[delta_col]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(
        results["insertion_label"],
        delta.fillna(0),
        color=["#4472C4" if v >= 0 else "#C00000" for v in delta.fillna(0)],
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Delta ROC-AUC vs referencia sin periodontales")
    ax.set_title("NHANES EBM - efecto de insertar periodontales")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "delta_vs_previous_by_position.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {path}")


def save_report(results):
    step(4, "Informe experimental")
    lines = [
        "EXPERIMENTO NHANES EBM - POSICION DEL BLOQUE PERIODONTAL",
        "=" * 72,
        "",
        "Modelo: ExplainableBoostingClassifier",
        "Diseno: 6 entrenamientos por posicion y una referencia final sin periodontales.",
        f"Validacion cruzada: {CV_FOLDS}-fold estratificada sobre train.",
        "Delta: compara contra el escenario equivalente sin periodontales.",
        "",
        results[[
            "insertion_label", "previous_blocks", "n_features", "ROC-AUC",
            "reference_auc_ebm", "delta_auc_vs_reference",
            "F1", "Sensitivity", "Specificity",
        ]].to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "Mejor AUC observado:",
    ]
    best = results.sort_values("ROC-AUC", ascending=False).iloc[0]
    lines.append(
        f'  {best["insertion_label"]}: ROC-AUC={best["ROC-AUC"]:.4f}, '
        f'F1={best["F1"]:.4f}'
    )
    report_path = os.path.join(OUTPUT_DIR, "ebm_periodontales_posiciones_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Informe guardado: {report_path}")


def main():
    print("\n" + "=" * 72)
    print("  NHANES - EBM - POSICIONES DEL BLOQUE PERIODONTAL")
    print("=" * 72)
    X_train, X_test, y_train, y_test = load_processed()
    results = evaluate_positions(X_train, X_test, y_train, y_test)
    make_plots(results)
    save_report(results)

    print("\n" + "=" * 72)
    print("  Resumen")
    print("=" * 72)
    print(results[[
        "insertion_label", "n_features", "ROC-AUC",
        "delta_auc_vs_reference", "F1",
    ]].round(4).to_string(index=False))
    print(f"\n  Resultados guardados en: {OUTPUT_DIR}\n")


if __name__ == "__main__":
    main()
