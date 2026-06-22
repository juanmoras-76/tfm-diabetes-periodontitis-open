"""
Ejecucion de control del flujo final sin sobrescribir data/processed.

Por defecto escribe en data/processed_control_<timestamp> y compara los
artefactos principales contra data/processed.

Uso:
  python scripts/run_control_reexecution.py
  python scripts/run_control_reexecution.py --output-root data/processed_control_manual
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURRENT_ROOT = PROJECT_ROOT / "data" / "processed"


RESULT_FILES = [
    "brfss/X_train.parquet",
    "brfss/X_test.parquet",
    "brfss/y_train.parquet",
    "brfss/y_test.parquet",
    "brfss/incremental_modelos_results.csv",
    "brfss/incremental_modelos_auc_pivot.csv",
    "esdea/X_train.parquet",
    "esdea/X_test.parquet",
    "esdea/y_train.parquet",
    "esdea/y_test.parquet",
    "esdea/incremental_modelos_results.csv",
    "esdea/incremental_modelos_auc_pivot.csv",
    "share/X_train.parquet",
    "share/X_test.parquet",
    "share/y_train.parquet",
    "share/y_test.parquet",
    "share/incremental_modelos_results.csv",
    "share/incremental_modelos_auc_pivot.csv",
    "nhanes/X_train.parquet",
    "nhanes/X_test.parquet",
    "nhanes/y_train.parquet",
    "nhanes/y_test.parquet",
    "nhanes/incremental_modelos_results.csv",
    "nhanes/incremental_modelos_auc_pivot.csv",
    "nhanes/periodontales_temprano/incremental_modelos_results.csv",
    "nhanes/periodontales_temprano/incremental_modelos_auc_pivot.csv",
    "nhanes/periodontales_temprano/comparacion_periodontales_temprano_vs_tardio.csv",
    "nhanes/ebm_periodontales_posiciones/ebm_periodontales_posiciones_results.csv",
    "nhanes/ebm_periodontales_posiciones/ebm_referencia_sin_periodontales.csv",
    "finalistas_optimization_summary.csv",
    "finalistas_stability_summary.csv",
    "finalistas_robust_evaluation.csv",
    "finalistas_calibration_results.csv",
    "finalistas_calibration_selected.csv",
    "oral_health_impact_results.csv",
    "oral_health_impact_scenarios.csv",
    "shap_feature_importance_all_datasets.csv",
    "shap_concept_importance_all_datasets.csv",
    "nhanes/interpretability/nhanes_clinical_profiles.csv",
    "nhanes/interpretability/nhanes_clinical_profiles_summary.csv",
    "nhanes/interpretability/nhanes_clinical_profile_pairs.csv",
]


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "data" / f"processed_control_{timestamp}"),
        help="Carpeta donde se guardara la ejecucion de control.",
    )
    return parser.parse_args()


def configure_paths() -> None:
    os.chdir(PROJECT_ROOT)
    for path in [
        PROJECT_ROOT,
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "src" / "esdea",
        PROJECT_ROOT / "src" / "brfss",
        PROJECT_ROOT / "src" / "share",
        PROJECT_ROOT / "src" / "nhanes",
        PROJECT_ROOT / "scripts",
    ]:
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


@contextmanager
def clean_argv(script_name: str):
    old_argv = sys.argv[:]
    sys.argv = [script_name]
    try:
        yield
    finally:
        sys.argv = old_argv


def run_step(name: str, func) -> None:
    start = time.perf_counter()
    print(f"\n{'=' * 80}\n{name}\n{'=' * 80}", flush=True)
    func()
    elapsed = time.perf_counter() - start
    print(f"\n[OK] {name} ({elapsed / 60:.1f} min)", flush=True)


def set_dataset_model_dirs(module, output_root: Path, dataset: str) -> None:
    dataset_dir = output_root / dataset
    module.INPUT_DIR = str(dataset_dir)
    module.OUTPUT_DIR = str(dataset_dir)
    module.PLOTS_DIR = str(dataset_dir / "plots")
    module.MODELS_DIR = str(dataset_dir / "models")


def run_pipelines(output_root: Path) -> None:
    brfss_pipe = importlib.import_module("src.brfss.brfss_2023_enhanced_pipeline")
    brfss_pipe.OUTPUT_DIR = str(output_root / "brfss")
    brfss_pipe.PLOTS_DIR = str(output_root / "brfss" / "plots")
    brfss_pipe.main()

    esdea_pipe = importlib.import_module("src.esdea.esdea_pipeline")
    esdea_pipe.OUTPUT_DIR = str(output_root / "esdea")
    esdea_pipe.PLOTS_DIR = str(output_root / "esdea" / "plots")
    esdea_pipe.main()

    share_pipe = importlib.import_module("src.share.share_pipeline")
    share_pipe.PROCESSED = str(output_root)
    share_pipe.main()

    nhanes_pipe = importlib.import_module("src.nhanes.nhanes_pipelines")
    nhanes_pipe.PROCESSED = str(output_root)
    nhanes_pipe.main()


def run_incremental_models(output_root: Path) -> None:
    brfss_models = importlib.import_module("src.brfss.brfss_2023_incremental_modelos")
    set_dataset_model_dirs(brfss_models, output_root, "brfss")
    brfss_models.main()

    esdea_models = importlib.import_module("src.esdea.esdea_incremental_modelos")
    esdea_dir = output_root / "esdea"
    esdea_models.OUTPUT_DIR = str(esdea_dir)
    esdea_models.PLOTS_DIR = str(esdea_dir / "plots")
    esdea_models.MODELS_DIR = str(esdea_dir / "models")
    esdea_models.main()

    share_models = importlib.import_module("src.share.share_incremental_modelos")
    set_dataset_model_dirs(share_models, output_root, "share")
    share_models.main()

    nhanes_models = importlib.import_module("src.nhanes.nhanes_incremental_modelos")
    set_dataset_model_dirs(nhanes_models, output_root, "nhanes")
    nhanes_models.main()


def run_nhanes_periodontal_experiments(output_root: Path) -> None:
    early = importlib.import_module("src.nhanes.nhanes_incremental_periodontales_temprano_modelos")
    early.INPUT_DIR = str(output_root / "nhanes")
    early.OUTPUT_DIR = str(output_root / "nhanes" / "periodontales_temprano")
    early.PLOTS_DIR = str(output_root / "nhanes" / "periodontales_temprano" / "plots")
    early.MODELS_DIR = str(output_root / "nhanes" / "periodontales_temprano" / "models")
    early.main()

    positions = importlib.import_module("src.nhanes.nhanes_ebm_periodontales_posiciones")
    positions.INPUT_DIR = str(output_root / "nhanes")
    positions.OUTPUT_DIR = str(output_root / "nhanes" / "ebm_periodontales_posiciones")
    positions.PLOTS_DIR = str(output_root / "nhanes" / "ebm_periodontales_posiciones" / "plots")
    positions.MAIN_RESULTS = str(output_root / "nhanes" / "incremental_modelos_results.csv")
    positions.main()


def run_final_analyses(output_root: Path) -> None:
    optim = importlib.import_module("scripts.optimizar_finalistas")
    optim.PROCESSED_DIR = output_root
    optim.SUMMARY_PATH = output_root / "finalistas_optimization_summary.csv"
    optim.STABILITY_PATH = output_root / "finalistas_stability_summary.csv"
    with clean_argv("optimizar_finalistas.py"):
        optim.main()

    robust = importlib.import_module("scripts.evaluar_finalistas_robusto")
    robust.PROCESSED_DIR = output_root
    robust.OUTPUT = output_root / "finalistas_robust_evaluation.csv"
    robust.main()

    calibration = importlib.import_module("scripts.analizar_calibracion_finalistas")
    calibration.PROCESSED_DIR = output_root
    calibration.RESULTS_OUTPUT = output_root / "finalistas_calibration_results.csv"
    calibration.SUMMARY_OUTPUT = output_root / "finalistas_calibration_selected.csv"
    calibration.main()

    shap_analysis = importlib.import_module("scripts.analizar_interpretabilidad_shap")
    shap_analysis.PROCESSED_DIR = output_root
    shap_analysis.GLOBAL_OUTPUT = output_root / "shap_feature_importance_all_datasets.csv"
    shap_analysis.CONCEPT_OUTPUT = output_root / "shap_concept_importance_all_datasets.csv"
    shap_analysis.main()

    oral = importlib.import_module("scripts.evaluar_impacto_salud_oral")
    oral.PROCESSED_DIR = output_root
    oral.OUTPUT = output_root / "oral_health_impact_results.csv"
    oral.DETAIL_OUTPUT = output_root / "oral_health_impact_scenarios.csv"
    oral.ROBUST_EVAL = output_root / "finalistas_robust_evaluation.csv"
    oral.main()

    profiles = importlib.import_module("scripts.analizar_perfiles_clinicos_nhanes")
    profiles.PROCESSED_DIR = output_root / "nhanes"
    profiles.OUTPUT_DIR = profiles.PROCESSED_DIR / "interpretability"
    profiles.PROFILES_OUTPUT = profiles.OUTPUT_DIR / "nhanes_clinical_profiles.csv"
    profiles.SUMMARY_OUTPUT = profiles.OUTPUT_DIR / "nhanes_clinical_profiles_summary.csv"
    profiles.PAIRS_OUTPUT = profiles.OUTPUT_DIR / "nhanes_clinical_profile_pairs.csv"
    profiles.PLOT_OUTPUT = profiles.OUTPUT_DIR / "nhanes_periodontitis_age_profiles.png"
    profiles.PAIRS_PLOT_OUTPUT = profiles.OUTPUT_DIR / "nhanes_periodontitis_pairs_prevalence.png"
    profiles.main()

    curves = importlib.import_module("scripts.generar_curvas_efecto_ebm")
    curves.DATASET_DIR = output_root / "nhanes"
    curves.OUTPUT_DIR = curves.DATASET_DIR / "optimization" / "plots"
    curves.MODEL_PATH = curves.DATASET_DIR / "optimization" / "models" / "EBM_optimized.pkl"
    curves.PREPROCESSOR_PATH = curves.DATASET_DIR / "preprocessor.pkl"
    curves.main()


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def compare_tables(current_path: Path, control_path: Path) -> dict:
    row = {
        "relative_path": str(control_path.relative_to(control_path.parents[0])),
        "current_exists": current_path.exists(),
        "control_exists": control_path.exists(),
        "same_shape": False,
        "same_columns": False,
        "exact_equal": False,
        "max_abs_numeric_diff": np.nan,
        "changed_cells": np.nan,
        "status": "missing",
    }
    if not current_path.exists() or not control_path.exists():
        return row

    current = read_table(current_path)
    control = read_table(control_path)
    row["same_shape"] = current.shape == control.shape
    row["same_columns"] = list(current.columns) == list(control.columns)
    row["exact_equal"] = bool(current.equals(control))

    if row["same_shape"] and row["same_columns"]:
        numeric_cols = [
            column for column in current.columns
            if pd.api.types.is_numeric_dtype(current[column])
            and pd.api.types.is_numeric_dtype(control[column])
            and not pd.api.types.is_bool_dtype(current[column])
            and not pd.api.types.is_bool_dtype(control[column])
        ]
        if numeric_cols:
            diffs = [
                (current[column].to_numpy() - control[column].to_numpy())
                for column in numeric_cols
            ]
            valid_diffs = [
                float(np.nanmax(np.abs(diff)))
                for diff in diffs
                if not np.isnan(diff).all()
            ]
            if valid_diffs:
                row["max_abs_numeric_diff"] = max(valid_diffs)
        changed = (current.astype(str) != control.astype(str)).to_numpy().sum()
        row["changed_cells"] = int(changed)

    if row["exact_equal"]:
        row["status"] = "identical"
    elif row["same_shape"] and row["same_columns"]:
        row["status"] = "same_structure_different_values"
    else:
        row["status"] = "different_structure"
    return row


def compare_results(output_root: Path) -> Path:
    rows = []
    for relative in RESULT_FILES:
        current_path = CURRENT_ROOT / relative
        control_path = output_root / relative
        row = compare_tables(current_path, control_path)
        row["relative_path"] = relative
        rows.append(row)
    comparison = pd.DataFrame(rows)
    output_path = output_root / "comparison_with_current.csv"
    comparison.to_csv(output_path, index=False)

    summary = {
        "output_root": str(output_root),
        "files_compared": int(len(comparison)),
        "identical": int((comparison["status"] == "identical").sum()),
        "same_structure_different_values": int((comparison["status"] == "same_structure_different_values").sum()),
        "different_structure": int((comparison["status"] == "different_structure").sum()),
        "missing": int((comparison["status"] == "missing").sum()),
    }
    with open(output_root / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nCOMPARACION CON RESULTADOS ACTUALES")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Detalle: {output_path}")
    return output_path


def main() -> None:
    args = parse_args()
    configure_paths()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Salida de control: {output_root}")

    run_step("1. Pipelines de datos", lambda: run_pipelines(output_root))
    run_step("2. Modelos incrementales por dataset", lambda: run_incremental_models(output_root))
    run_step("3. Experimentos periodontales NHANES", lambda: run_nhanes_periodontal_experiments(output_root))
    run_step("4. Analisis finales", lambda: run_final_analyses(output_root))
    run_step("5. Comparacion contra data/processed actual", lambda: compare_results(output_root))


if __name__ == "__main__":
    main()
