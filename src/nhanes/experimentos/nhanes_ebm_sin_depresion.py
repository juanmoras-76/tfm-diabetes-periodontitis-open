"""
Ablacion aislada de DEPRESSION en el EBM final de NHANES.

El experimento reutiliza las matrices ya procesadas para conservar exactamente los
mismos registros, la misma particion train/test y el mismo tratamiento del resto de
variables. Compara dos ajustes nuevos del EBM optimizado:

  1. Control: todas las variables del escenario final actual.
  2. Sin depresion: las mismas variables excepto DEPRESSION.

No modifica el pipeline ni sus artefactos oficiales. Todas las salidas se guardan en
data/processed/nhanes/experimentos/ebm_sin_depresion.

Uso:
  python src/nhanes/experimentos/nhanes_ebm_sin_depresion.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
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
BOOTSTRAP_REPEATS = 1000

DATASET_DIR = Path("data/processed/nhanes")
MODEL_PATH = DATASET_DIR / "optimization" / "models" / "EBM_optimized.pkl"
OUTPUT_DIR = DATASET_DIR / "experimentos" / "ebm_sin_depresion"
DEPRESSION_COLUMN = "DEPRESSION"


def load_inputs():
    required = [
        DATASET_DIR / "X_train.parquet",
        DATASET_DIR / "X_test.parquet",
        DATASET_DIR / "y_train.parquet",
        DATASET_DIR / "y_test.parquet",
        MODEL_PATH,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Faltan artefactos necesarios: {missing}")

    X_train = pd.read_parquet(DATASET_DIR / "X_train.parquet")
    X_test = pd.read_parquet(DATASET_DIR / "X_test.parquet")
    y_train = pd.read_parquet(DATASET_DIR / "y_train.parquet").squeeze().astype(int)
    y_test = pd.read_parquet(DATASET_DIR / "y_test.parquet").squeeze().astype(int)
    model_template = joblib.load(MODEL_PATH)

    if DEPRESSION_COLUMN not in X_train.columns:
        raise KeyError(f"{DEPRESSION_COLUMN} no existe en la matriz de entrenamiento")
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train y test no tienen las mismas columnas o el mismo orden")

    return X_train, X_test, y_train, y_test, model_template


def optimal_youden_threshold(y_true, probabilities):
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    return float(thresholds[np.argmax(tpr - fpr)])


def classification_metrics(y_true, probabilities, threshold):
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


def evaluate_variant(name, X_train, X_test, y_train, y_test, model_template):
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    oof_probabilities = cross_val_predict(
        clone(model_template),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    threshold = optimal_youden_threshold(y_train, oof_probabilities)

    model = clone(model_template)
    model.fit(X_train, y_train)
    test_probabilities = model.predict_proba(X_test)[:, 1]

    row = {
        "variant": name,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": X_train.shape[1],
        "cv_folds": CV_FOLDS,
        "threshold_source": "train_oof_youden",
        "threshold": threshold,
        "oof_roc_auc": roc_auc_score(y_train, oof_probabilities),
        "oof_pr_auc": average_precision_score(y_train, oof_probabilities),
        "test_roc_auc": roc_auc_score(y_test, test_probabilities),
        "test_pr_auc": average_precision_score(y_test, test_probabilities),
        "test_brier": brier_score_loss(y_test, test_probabilities),
        **classification_metrics(y_test, test_probabilities, threshold),
    }
    return row, model, test_probabilities


def paired_bootstrap(y_true, control_probabilities, reduced_probabilities):
    y_true = np.asarray(y_true)
    control_probabilities = np.asarray(control_probabilities)
    reduced_probabilities = np.asarray(reduced_probabilities)
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    for repeat in range(BOOTSTRAP_REPEATS):
        indices = rng.integers(0, len(y_true), len(y_true))
        sampled_y = y_true[indices]
        if np.unique(sampled_y).size < 2:
            continue
        control = control_probabilities[indices]
        reduced = reduced_probabilities[indices]
        rows.append({
            "repeat": repeat + 1,
            "delta_roc_auc_sin_menos_control": (
                roc_auc_score(sampled_y, reduced)
                - roc_auc_score(sampled_y, control)
            ),
            "delta_pr_auc_sin_menos_control": (
                average_precision_score(sampled_y, reduced)
                - average_precision_score(sampled_y, control)
            ),
            "delta_brier_sin_menos_control": (
                brier_score_loss(sampled_y, reduced)
                - brier_score_loss(sampled_y, control)
            ),
        })

    bootstrap = pd.DataFrame(rows)
    summary = {}
    for metric in (
        "delta_roc_auc_sin_menos_control",
        "delta_pr_auc_sin_menos_control",
        "delta_brier_sin_menos_control",
    ):
        values = bootstrap[metric]
        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_ci95_low"] = float(values.quantile(0.025))
        summary[f"{metric}_ci95_high"] = float(values.quantile(0.975))
        summary[f"{metric}_prob_gt_zero"] = float((values > 0).mean())
    return bootstrap, summary


def save_plot(results):
    metrics = ["test_roc_auc", "test_pr_auc", "f1", "test_brier"]
    labels = ["ROC-AUC", "PR-AUC", "F1", "Brier (menor es mejor)"]
    colors = ["#3B6EA8", "#C7534F"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 3.6))
    for ax, metric, label in zip(axes, metrics, labels):
        values = results[metric].to_numpy()
        bars = ax.bar(["Actual", "Sin depresion"], values, color=colors, width=0.65)
        ax.set_title(label, fontsize=10)
        ax.tick_params(axis="x", labelrotation=18, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        lower = max(0.0, float(values.min()) - 0.04)
        upper = min(1.0, float(values.max()) + 0.04)
        ax.set_ylim(lower, upper)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (upper - lower) * 0.025,
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle("NHANES - ablacion de depresion en EBM", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "comparacion_metricas.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_report(results, delta_summary):
    control = results.loc[results["variant"] == "actual_con_depresion"].iloc[0]
    reduced = results.loc[results["variant"] == "sin_depresion"].iloc[0]
    lines = [
        "EXPERIMENTO NHANES - EBM SIN DEPRESION",
        "=" * 52,
        "",
        "Diseno: mismos registros, mismo split, mismo target y mismos hiperparametros.",
        "El umbral de cada variante se obtiene con Youden sobre predicciones OOF de train.",
        f"Bootstrap pareado: {BOOTSTRAP_REPEATS} remuestreos del mismo conjunto test.",
        "",
        f"Control:       {int(control['n_features'])} variables",
        f"Sin depresion: {int(reduced['n_features'])} variables",
        "",
        "METRICAS EN TEST",
        "-" * 52,
    ]
    for metric in (
        "test_roc_auc", "test_pr_auc", "test_brier", "threshold",
        "f1", "sensitivity", "specificity", "accuracy", "precision",
    ):
        delta = reduced[metric] - control[metric]
        lines.append(
            f"{metric:<16} actual={control[metric]:.6f}  "
            f"sin={reduced[metric]:.6f}  delta={delta:+.6f}"
        )

    lines.extend([
        "",
        "BOOTSTRAP PAREADO: SIN DEPRESION - CONTROL",
        "-" * 52,
    ])
    for metric in (
        "delta_roc_auc_sin_menos_control",
        "delta_pr_auc_sin_menos_control",
        "delta_brier_sin_menos_control",
    ):
        lines.append(
            f"{metric}: media={delta_summary[f'{metric}_mean']:+.6f}; "
            f"IC95%=[{delta_summary[f'{metric}_ci95_low']:+.6f}, "
            f"{delta_summary[f'{metric}_ci95_high']:+.6f}]"
        )

    (OUTPUT_DIR / "informe.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, model_template = load_inputs()

    variants = {
        "actual_con_depresion": (X_train, X_test),
        "sin_depresion": (
            X_train.drop(columns=[DEPRESSION_COLUMN]),
            X_test.drop(columns=[DEPRESSION_COLUMN]),
        ),
    }

    rows = []
    probabilities = {}
    for name, (variant_train, variant_test) in variants.items():
        print(f"Evaluando {name}: {variant_train.shape[1]} variables")
        row, model, test_probabilities = evaluate_variant(
            name,
            variant_train,
            variant_test,
            y_train,
            y_test,
            model_template,
        )
        rows.append(row)
        probabilities[name] = test_probabilities
        joblib.dump(model, OUTPUT_DIR / f"EBM_{name}.pkl")
        print(
            f"  ROC-AUC={row['test_roc_auc']:.6f} "
            f"PR-AUC={row['test_pr_auc']:.6f} F1={row['f1']:.6f}"
        )

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "resultados.csv", index=False)

    predictions = pd.DataFrame({
        "y_true": y_test.to_numpy(),
        "prob_actual_con_depresion": probabilities["actual_con_depresion"],
        "prob_sin_depresion": probabilities["sin_depresion"],
    })
    predictions["delta_prob_sin_menos_control"] = (
        predictions["prob_sin_depresion"]
        - predictions["prob_actual_con_depresion"]
    )
    predictions.to_parquet(OUTPUT_DIR / "predicciones_test.parquet", index=False)

    bootstrap, delta_summary = paired_bootstrap(
        y_test,
        probabilities["actual_con_depresion"],
        probabilities["sin_depresion"],
    )
    bootstrap.to_csv(OUTPUT_DIR / "bootstrap_pareado.csv", index=False)
    pd.DataFrame([delta_summary]).to_csv(
        OUTPUT_DIR / "bootstrap_resumen.csv",
        index=False,
    )

    save_plot(results)
    save_report(results, delta_summary)
    print(f"\nResultados guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
