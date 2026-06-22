"""Evalua EBM usando cada bloque conceptual de forma aislada.

El experimento reutiliza las particiones train/test procesadas del proyecto.
Para cada bloque se optimiza un EBM con una busqueda de hiperparametros acotada
(mismo grid que scripts/optimizar_finalistas.py), se selecciona el metodo de
calibracion (sin recalibrar, Platt scaling o regresion isotonica) por Brier
score out-of-fold de entrenamiento (mismo criterio que
scripts/analizar_calibracion_finalistas.py), y el umbral de clasificacion se
aprende con el indice de Youden sobre esas mismas predicciones out-of-fold.
Las metricas de test se acompanan de intervalos de confianza al 95% obtenidos
por bootstrap (mismo procedimiento que scripts/evaluar_finalistas_robusto.py).

Salida principal:
    docs/por bloques/resultados_ebm_por_bloques.xlsx
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_OUTPUT = ROOT / "docs" / "por bloques" / "resultados_ebm_por_bloques.xlsx"
RANDOM_SEED = 42

GRID_SEARCH_CV_FOLDS = 3
CALIBRATION_SELECTION_CV_FOLDS = 3
CALIBRATION_FINAL_CV_FOLDS = 5
BOOTSTRAP_REPEATS = 300

EBM_GRID = {
    "interactions": [1, 2, 3, 4],
    "learning_rate": [0.055, 0.065, 0.075, 0.085, 0.1],
    "max_rounds": [500],
}

CALIBRATION_METHODS = ("raw", "sigmoid", "isotonic")
CALIBRATION_LABELS = {
    "raw": "Sin recalibrar",
    "sigmoid": "Platt scaling",
    "isotonic": "Regresión isotónica",
}

BLOCK_ORDER = (
    "sociodemografia_antropometria",
    "estilo_vida",
    "comorbilidades",
    "acceso_medicacion",
    "salud_oral_periodontitis",
)

BLOCK_LABELS = {
    "sociodemografia_antropometria": "Sociodemografía y antropometría",
    "estilo_vida": "Estilo de vida",
    "comorbilidades": "Comorbilidades",
    "acceso_medicacion": "Acceso sanitario y medicación",
    "salud_oral_periodontitis": "Salud oral o periodontitis",
}

BLOCKS = {
    "brfss": {
        "sociodemografia_antropometria": [
            "_AGE80", "SEXVAR", "EDUCA", "INCOME3", "BMI", "GENHLTH",
            "EMPLOY1_2.0", "EMPLOY1_3.0", "EMPLOY1_4.0", "EMPLOY1_5.0",
            "EMPLOY1_6.0", "EMPLOY1_7.0", "EMPLOY1_8.0",
        ],
        "estilo_vida": [
            "EXERANY2", "_TOTINDA", "_PACAT3", "_PASTRNG", "DRNKANY6",
            "_RFDRHV8", "AVEDRNK3", "_SMOKER3_2.0", "_SMOKER3_3.0",
            "_SMOKER3_4.0",
        ],
        "comorbilidades": [
            "PHYSHLTH", "MENTHLTH", "ADDEPEV3", "CVDINFR4", "CHCKDNY2",
            "HAVARTH4", "ASTHMA3", "BPHIGH6", "TOLDHI3",
        ],
        "acceso_medicacion": [
            "CHOLCHK3", "CHECKUP1", "MEDCOST1", "PERSDOC3", "CHOLMED3",
        ],
        "salud_oral_periodontitis": [],
    },
    "esdea": {
        "sociodemografia_antropometria": [
            "EDADa", "SEXOa", "NIVEST", "CLASE_PR", "BMI",
        ],
        "estilo_vida": ["O2", "Q1", "R1", "CMD1", "R3"],
        "comorbilidades": [
            "C1", "CUADROS_DEPRESIVOS", "C5a_1", "C5a_2", "C5a_6",
            "C5a_10", "C5a_15", "C5a_21", "C5a_24", "C5a_30",
        ],
        "acceso_medicacion": [
            "I1", "K3_12a", "K3_18a", "M3_1", "M3_2", "L1", "L6",
        ],
        "salud_oral_periodontitis": [
            "C4", "I14", "I17_2", "I17_4", "I17_5", "I17_7",
        ],
    },
    "share": {
        "sociodemografia_antropometria": [
            "age", "female", "isced1997_r", "co007_", "bmi", "sphus",
        ],
        "estilo_vida": [
            "smoking", "ever_smoked", "vigorous", "moderate_act", "alcohol",
            "alcohol_units",
        ],
        "comorbilidades": [
            "eurod", "hta", "colesterol_dx", "infarto", "ictus",
            "enf_pulmonar", "artritis", "irc", "afect_dx",
        ],
        "acceso_medicacion": [
            "med_hta", "med_colesterol", "doctor_visits", "flu_vaccine",
        ],
        "salud_oral_periodontitis": ["dentist_12m"],
    },
    "nhanes": {
        "sociodemografia_antropometria": [
            "RIDAGEYR", "RIAGENDR", "DMDEDUC2", "INDFMPIR", "BMXBMI",
            "BMXWAIST", "HUQ010",
        ],
        "estilo_vida": [
            "SMK_STATUS", "ALQ101", "ALQ130", "PAQ650", "PAQ665",
            "PAD680", "SLD010H",
        ],
        "comorbilidades": [
            "BPQ020", "BPQ080", "MCQ010", "MCQ160E", "MCQ160A",
            "MCQ160L", "MCQ300C", "WHQ030_SP", "WHQ030_BP",
        ],
        "acceso_medicacion": ["BPQ050A", "BPQ100D"],
        "salud_oral_periodontitis": [
            "PERIO_PD_MEAN", "PERIO_PD_MAX", "PERIO_LA_MEAN", "PERIO_LA_MAX",
            "PERIO_MODERATE", "PERIO_SEVERE",
        ],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(BLOCKS),
        default=list(BLOCKS),
        help="Datasets a ejecutar. Por defecto se ejecutan los cuatro.",
    )
    parser.add_argument(
        "--blocks",
        nargs="+",
        choices=BLOCK_ORDER,
        default=list(BLOCK_ORDER),
        help="Bloques aislados a evaluar. Por defecto se ejecutan los cinco.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=GRID_SEARCH_CV_FOLDS,
        help="Folds usados en la busqueda de hiperparametros y en la seleccion de calibracion.",
    )
    parser.add_argument(
        "--bootstrap-repeats",
        type=int,
        default=BOOTSTRAP_REPEATS,
        help="Repeticiones de bootstrap para los intervalos de confianza al 95%.",
    )
    return parser.parse_args()


def load_processed(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    directory = PROCESSED_DIR / dataset
    required = ["X_train.parquet", "X_test.parquet", "y_train.parquet", "y_test.parquet"]
    missing = [name for name in required if not (directory / name).exists()]
    if missing:
        raise FileNotFoundError(f"Faltan artefactos de {dataset}: {missing}")

    X_train = pd.read_parquet(directory / "X_train.parquet")
    X_test = pd.read_parquet(directory / "X_test.parquet")
    y_train = pd.read_parquet(directory / "y_train.parquet").squeeze().astype(int)
    y_test = pd.read_parquet(directory / "y_test.parquet").squeeze().astype(int)

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(f"Las columnas train/test no coinciden en {dataset}.")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError(f"Los tamaños de X e y no coinciden en {dataset}.")
    return X_train, X_test, y_train, y_test


def resolve_columns(requested: list[str], available: pd.Index) -> tuple[list[str], list[str]]:
    resolved: list[str] = []
    missing: list[str] = []
    available_list = list(available)

    for variable in requested:
        if variable in available:
            candidates = [variable]
        else:
            candidates = [column for column in available_list if column.startswith(f"{variable}_")]
        if not candidates:
            missing.append(variable)
            continue
        for column in candidates:
            if column not in resolved:
                resolved.append(column)
    return resolved, missing


def base_ebm_estimator() -> ExplainableBoostingClassifier:
    return ExplainableBoostingClassifier(
        max_bins=256,
        max_interaction_bins=32,
        outer_bags=4,
        early_stopping_rounds=50,
        random_state=RANDOM_SEED,
        # Evita avisos espurios del resource tracker de joblib en Windows.
        n_jobs=1,
    )


def ebm_param_grid(n_features: int) -> dict[str, list]:
    possible_pairs = n_features * (n_features - 1) // 2
    interactions = sorted({min(value, possible_pairs) for value in EBM_GRID["interactions"]})
    return {
        "interactions": interactions,
        "learning_rate": EBM_GRID["learning_rate"],
        "max_rounds": EBM_GRID["max_rounds"],
    }


def search_best_ebm(
    X_train_block: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
) -> tuple[ExplainableBoostingClassifier, dict, int]:
    grid = ebm_param_grid(X_train_block.shape[1])
    combinations = math.prod(len(values) for values in grid.values())
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    search = GridSearchCV(
        estimator=base_ebm_estimator(),
        param_grid=grid,
        scoring="roc_auc",
        cv=cv,
        refit=True,
        n_jobs=-1,
        return_train_score=False,
    )
    search.fit(X_train_block, y_train)
    return search.best_estimator_, search.best_params_, combinations


def make_calibrated_estimator(base_model, method: str, calibration_folds: int):
    if method == "raw":
        return clone(base_model)
    return CalibratedClassifierCV(
        estimator=clone(base_model),
        method=method,
        cv=calibration_folds,
        n_jobs=1,
    )


def select_calibration(
    base_model: ExplainableBoostingClassifier,
    X_train_block: pd.DataFrame,
    X_test_block: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    selection_cv_folds: int,
) -> tuple[str, dict[str, np.ndarray], dict[str, np.ndarray], list[dict]]:
    outer_cv = StratifiedKFold(
        n_splits=selection_cv_folds,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    oof_by_method: dict[str, np.ndarray] = {}
    test_by_method: dict[str, np.ndarray] = {}
    detail_rows: list[dict] = []

    for method in CALIBRATION_METHODS:
        selection_estimator = make_calibrated_estimator(base_model, method, selection_cv_folds)
        oof_probability = cross_val_predict(
            selection_estimator,
            X_train_block,
            y_train,
            cv=outer_cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        train_oof_brier = brier_score_loss(y_train, oof_probability)

        final_estimator = make_calibrated_estimator(base_model, method, CALIBRATION_FINAL_CV_FOLDS)
        final_estimator.fit(X_train_block, y_train)
        test_probability = final_estimator.predict_proba(X_test_block)[:, 1]

        oof_by_method[method] = oof_probability
        test_by_method[method] = test_probability
        detail_rows.append({
            "metodo": method,
            "metodo_label": CALIBRATION_LABELS[method],
            "train_oof_brier": train_oof_brier,
            "test_brier": brier_score_loss(y_test, test_probability),
        })

    best_method = min(detail_rows, key=lambda row: row["train_oof_brier"])["metodo"]
    for row in detail_rows:
        row["seleccionado"] = row["metodo"] == best_method
    return best_method, oof_by_method, test_by_method, detail_rows


def youden_threshold(y_true: pd.Series | np.ndarray, probability: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, probability)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    finite_indices = np.flatnonzero(finite)
    best_local = int(np.argmax((tpr - fpr)[finite]))
    return float(thresholds[finite_indices[best_local]])


def calculate_metrics(
    y_true: pd.Series,
    probability: np.ndarray,
    threshold: float,
) -> tuple[dict[str, float | int], np.ndarray]:
    prediction = (probability >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else math.nan
    metrics = {
        "roc_auc": roc_auc_score(y_true, probability),
        "pr_auc": average_precision_score(y_true, probability),
        "brier": brier_score_loss(y_true, probability),
        "log_loss": log_loss(y_true, probability, labels=[0, 1]),
        "accuracy": accuracy_score(y_true, prediction),
        "f1": f1_score(y_true, prediction, zero_division=0),
        "sensibilidad": recall_score(y_true, prediction, zero_division=0),
        "especificidad": specificity,
        "precision": precision_score(y_true, prediction, zero_division=0),
        "tasa_predicha_positiva": float(prediction.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics, prediction


def bootstrap_intervals(
    y_true: pd.Series,
    probability: np.ndarray,
    threshold: float,
    repeats: int,
) -> dict[str, float]:
    y_true_array = np.asarray(y_true)
    probability_array = np.asarray(probability)
    rng = np.random.default_rng(RANDOM_SEED)
    samples: dict[str, list[float]] = {
        key: [] for key in ("roc_auc", "pr_auc", "f1", "sensibilidad", "especificidad", "accuracy", "precision")
    }

    for _ in range(repeats):
        indices = rng.integers(0, len(y_true_array), len(y_true_array))
        sampled_y = y_true_array[indices]
        if np.unique(sampled_y).size < 2:
            continue
        sampled_probability = probability_array[indices]
        sampled_prediction = (sampled_probability >= threshold).astype(np.int8)
        tn, fp, _fn, _tp = confusion_matrix(sampled_y, sampled_prediction, labels=[0, 1]).ravel()

        samples["roc_auc"].append(roc_auc_score(sampled_y, sampled_probability))
        samples["pr_auc"].append(average_precision_score(sampled_y, sampled_probability))
        samples["f1"].append(f1_score(sampled_y, sampled_prediction, zero_division=0))
        samples["sensibilidad"].append(recall_score(sampled_y, sampled_prediction, zero_division=0))
        samples["especificidad"].append(tn / (tn + fp) if (tn + fp) else math.nan)
        samples["accuracy"].append(accuracy_score(sampled_y, sampled_prediction))
        samples["precision"].append(precision_score(sampled_y, sampled_prediction, zero_division=0))

    intervals: dict[str, float] = {}
    for key, values in samples.items():
        clean_values = [value for value in values if not (isinstance(value, float) and math.isnan(value))]
        intervals[f"{key}_ci95_low"] = float(np.percentile(clean_values, 2.5)) if clean_values else math.nan
        intervals[f"{key}_ci95_high"] = float(np.percentile(clean_values, 97.5)) if clean_values else math.nan
    return intervals


def evaluate_block(
    dataset: str,
    block: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv_folds: int,
    bootstrap_repeats: int,
) -> tuple[dict, pd.DataFrame, list[dict], list[dict]]:
    requested = BLOCKS[dataset][block]
    selected, missing = resolve_columns(requested, X_train.columns)
    variable_rows = []

    for variable in requested:
        processed, absent = resolve_columns([variable], X_train.columns)
        variable_rows.append({
            "dataset": dataset.upper() if dataset != "esdea" else "ESdE",
            "bloque": BLOCK_LABELS[block],
            "variable_solicitada": variable,
            "variables_procesadas": "; ".join(processed),
            "estado": "ausente" if absent else "incluida",
        })

    base = {
        "dataset": dataset.upper() if dataset != "esdea" else "ESdE",
        "bloque_id": block,
        "bloque": BLOCK_LABELS[block],
        "modelo": "EBM",
        "origen_umbral": "Youden sobre probabilidades OOF de entrenamiento (método de calibración seleccionado)",
        "cv_folds_busqueda_y_calibracion": cv_folds,
        "bootstrap_repeats": bootstrap_repeats,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "prevalencia_train": float(y_train.mean()),
        "prevalencia_test": float(y_test.mean()),
        "n_variables": len(selected),
        "variables": "; ".join(selected),
        "variables_no_encontradas": "; ".join(missing),
    }

    if not requested:
        base.update({
            "estado": "no_disponible",
            "nota": "El pipeline BRFSS 2023 no contiene variables de salud oral.",
        })
        return base, pd.DataFrame(), variable_rows, []
    if missing:
        raise ValueError(f"Variables no encontradas en {dataset}/{block}: {missing}")

    X_train_block = X_train[selected]
    X_test_block = X_test[selected]
    print(f"    {BLOCK_LABELS[block]}: {len(selected)} variables", flush=True)

    started = time.perf_counter()
    print("      buscando hiperparametros EBM...", flush=True)
    best_model, best_params, combinations = search_best_ebm(X_train_block, y_train, cv_folds)
    search_seconds = time.perf_counter() - started

    started = time.perf_counter()
    print("      seleccionando calibracion...", flush=True)
    best_method, oof_by_method, test_by_method, calibration_detail = select_calibration(
        best_model, X_train_block, X_test_block, y_train, y_test, cv_folds,
    )
    calibration_seconds = time.perf_counter() - started

    oof_probability = oof_by_method[best_method]
    test_probability = test_by_method[best_method]
    threshold = youden_threshold(y_train, oof_probability)
    metrics, prediction = calculate_metrics(y_test, test_probability, threshold)
    ci = bootstrap_intervals(y_test, test_probability, threshold, bootstrap_repeats)

    n_features = len(selected)
    possible_pairs = n_features * (n_features - 1) // 2
    interactions_used = min(int(best_params["interactions"]), possible_pairs)

    base.update({
        "estado": "ok",
        "nota": "",
        "hiperparametros_ebm": json.dumps(best_params, ensure_ascii=False, sort_keys=True),
        "combinaciones_evaluadas": combinations,
        "interacciones_efectivas": interactions_used,
        "calibracion_metodo": CALIBRATION_LABELS[best_method],
        "train_oof_brier_seleccionado": next(
            row["train_oof_brier"] for row in calibration_detail if row["metodo"] == best_method
        ),
        "umbral_youden": threshold,
        "oof_roc_auc_train": roc_auc_score(y_train, oof_probability),
        "oof_pr_auc_train": average_precision_score(y_train, oof_probability),
        "segundos_busqueda_hiperparametros": search_seconds,
        "segundos_seleccion_calibracion": calibration_seconds,
        **metrics,
        **ci,
    })

    calibration_rows = [
        {
            "dataset": base["dataset"],
            "bloque": BLOCK_LABELS[block],
            "metodo": CALIBRATION_LABELS[row["metodo"]],
            "train_oof_brier": row["train_oof_brier"],
            "test_brier": row["test_brier"],
            "seleccionado": "Sí" if row["seleccionado"] else "No",
        }
        for row in calibration_detail
    ]

    predictions = pd.DataFrame({
        "dataset": base["dataset"],
        "bloque_id": block,
        "bloque": BLOCK_LABELS[block],
        "fila_test": np.arange(1, len(y_test) + 1, dtype=np.int32),
        "indice_original": X_test.index.astype(str),
        "clase_real": y_test.to_numpy(dtype=np.int8),
        "probabilidad_calibrada": test_probability,
        "metodo_calibracion": CALIBRATION_LABELS[best_method],
        "umbral_youden": threshold,
        "prediccion": prediction,
        "acierto": (prediction == y_test.to_numpy()).astype(np.int8),
    })
    del best_model, X_train_block, X_test_block, oof_by_method, test_by_method
    gc.collect()
    return base, predictions, variable_rows, calibration_rows


def excel_value(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_sheet(workbook: Workbook, name: str, dataframe: pd.DataFrame, widths: dict[str, int] | None = None):
    worksheet = workbook.create_sheet(title=name[:31])
    worksheet.freeze_panes = "A2"
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    header_cells = []
    for column in dataframe.columns:
        cell = WriteOnlyCell(worksheet, value=str(column))
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        header_cells.append(cell)
    worksheet.append(header_cells)

    for row in dataframe.itertuples(index=False, name=None):
        worksheet.append([excel_value(value) for value in row])

    if len(dataframe.columns):
        worksheet.auto_filter.ref = f"A1:{get_column_letter(len(dataframe.columns))}{len(dataframe) + 1}"
    for index, column in enumerate(dataframe.columns, start=1):
        default_width = min(max(len(str(column)) + 2, 12), 28)
        worksheet.column_dimensions[get_column_letter(index)].width = (
            widths.get(column, default_width) if widths else default_width
        )


def save_excel(
    output: Path,
    summary: pd.DataFrame,
    variables: pd.DataFrame,
    calibration: pd.DataFrame,
    predictions_by_dataset: dict[str, list[pd.DataFrame]],
    cv_folds: int,
    bootstrap_repeats: int,
):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.xlsx")
    workbook = Workbook(write_only=True)
    workbook.remove(workbook.create_sheet())

    metric_order = [
        "dataset", "bloque_id", "bloque", "estado", "n_variables", "n_train",
        "n_test", "prevalencia_train", "prevalencia_test",
        "roc_auc", "roc_auc_ci95_low", "roc_auc_ci95_high",
        "pr_auc", "pr_auc_ci95_low", "pr_auc_ci95_high",
        "f1", "f1_ci95_low", "f1_ci95_high",
        "sensibilidad", "sensibilidad_ci95_low", "sensibilidad_ci95_high",
        "especificidad", "especificidad_ci95_low", "especificidad_ci95_high",
        "accuracy", "accuracy_ci95_low", "accuracy_ci95_high",
        "precision", "precision_ci95_low", "precision_ci95_high",
        "brier", "log_loss", "umbral_youden", "calibracion_metodo",
        "train_oof_brier_seleccionado", "tasa_predicha_positiva",
        "tn", "fp", "fn", "tp", "oof_roc_auc_train", "oof_pr_auc_train",
        "hiperparametros_ebm", "combinaciones_evaluadas", "interacciones_efectivas",
        "segundos_busqueda_hiperparametros", "segundos_seleccion_calibracion",
        "modelo", "origen_umbral", "cv_folds_busqueda_y_calibracion",
        "bootstrap_repeats", "variables", "variables_no_encontradas", "nota",
    ]
    summary = summary.reindex(columns=metric_order)
    write_sheet(
        workbook,
        "resumen",
        summary,
        widths={"bloque": 34, "variables": 70, "nota": 55, "hiperparametros_ebm": 45},
    )

    comparison = summary.pivot(index="bloque", columns="dataset", values="roc_auc").reset_index()
    write_sheet(workbook, "comparativa_roc_auc", comparison, widths={"bloque": 34})
    write_sheet(
        workbook,
        "variables",
        variables,
        widths={"bloque": 34, "variable_solicitada": 25, "variables_procesadas": 45},
    )
    write_sheet(
        workbook,
        "calibracion_detalle",
        calibration,
        widths={"bloque": 34, "metodo": 20},
    )

    methodology = pd.DataFrame([
        ("Modelo", "Explainable Boosting Machine (EBM)"),
        ("Diseño", "Cada entrenamiento usa exclusivamente un bloque conceptual."),
        ("Hiperparámetros", f"Búsqueda en rejilla acotada (interactions, learning_rate, max_rounds) con {cv_folds} folds, igual que scripts/optimizar_finalistas.py."),
        ("Calibración", "Se compara sin recalibrar, Platt scaling y regresión isotónica; se selecciona la de menor Brier score out-of-fold de train, igual que scripts/analizar_calibracion_finalistas.py."),
        ("Probabilidades", "Salida de predict_proba del método de calibración seleccionado."),
        ("Partición", "Se reutilizan los conjuntos train/test procesados del proyecto."),
        ("Umbral", f"Youden obtenido con predicciones out-of-fold de train ({cv_folds} folds) del método de calibración seleccionado."),
        ("Intervalos de confianza", f"Bootstrap con {bootstrap_repeats} remuestreos del conjunto de test (percentiles 2,5 y 97,5), igual que scripts/evaluar_finalistas_robusto.py."),
        ("Test", "Solo se utiliza para las métricas finales y los intervalos de confianza."),
        ("Semilla", str(RANDOM_SEED)),
        ("Fecha de ejecución", datetime.now().astimezone().isoformat(timespec="seconds")),
    ], columns=["elemento", "descripcion"])
    write_sheet(workbook, "metodologia", methodology, widths={"elemento": 24, "descripcion": 90})

    for dataset, frames in predictions_by_dataset.items():
        if not frames:
            continue
        predictions = pd.concat(frames, ignore_index=True)
        write_sheet(
            workbook,
            f"pred_{dataset}",
            predictions,
            widths={"bloque": 34, "indice_original": 18, "probabilidad_calibrada": 22},
        )
        del predictions
        gc.collect()

    workbook.save(temporary)
    temporary.replace(output)


def main():
    args = parse_args()
    if args.cv_folds < 2:
        raise ValueError("--cv-folds debe ser al menos 2.")
    if args.bootstrap_repeats < 1:
        raise ValueError("--bootstrap-repeats debe ser al menos 1.")

    print("EBM POR BLOQUES AISLADOS", flush=True)
    print(f"Hiperparametros: busqueda en rejilla con {args.cv_folds} folds", flush=True)
    print(f"Calibracion: seleccion por Brier OOF entre {CALIBRATION_METHODS}", flush=True)
    print(f"Intervalos de confianza: bootstrap con {args.bootstrap_repeats} repeticiones", flush=True)
    print(f"Salida: {args.output}", flush=True)
    summary_rows: list[dict] = []
    variable_rows: list[dict] = []
    calibration_rows: list[dict] = []
    predictions_by_dataset: dict[str, list[pd.DataFrame]] = OrderedDict(
        (dataset, []) for dataset in args.datasets
    )

    for dataset in args.datasets:
        print(f"\n[{dataset.upper()}] cargando datos", flush=True)
        X_train, X_test, y_train, y_test = load_processed(dataset)
        for block in args.blocks:
            result, predictions, variables, calibration = evaluate_block(
                dataset,
                block,
                X_train,
                X_test,
                y_train,
                y_test,
                args.cv_folds,
                args.bootstrap_repeats,
            )
            summary_rows.append(result)
            variable_rows.extend(variables)
            calibration_rows.extend(calibration)
            if not predictions.empty:
                predictions_by_dataset[dataset].append(predictions)
                print(
                    f"      ROC-AUC={result['roc_auc']:.4f} "
                    f"[{result['roc_auc_ci95_low']:.4f}; {result['roc_auc_ci95_high']:.4f}] "
                    f"PR-AUC={result['pr_auc']:.4f} F1={result['f1']:.4f} "
                    f"calibracion={result['calibracion_metodo']}",
                    flush=True,
                )
            else:
                print(f"    {BLOCK_LABELS[block]}: no disponible", flush=True)

        del X_train, X_test, y_train, y_test
        gc.collect()

    summary = pd.DataFrame(summary_rows)
    variables = pd.DataFrame(variable_rows)
    calibration = pd.DataFrame(calibration_rows)
    save_excel(
        args.output, summary, variables, calibration, predictions_by_dataset,
        args.cv_folds, args.bootstrap_repeats,
    )
    print(f"\nExcel guardado: {args.output}", flush=True)
    print(f"Entrenamientos completados: {(summary['estado'] == 'ok').sum()}", flush=True)


if __name__ == "__main__":
    main()
