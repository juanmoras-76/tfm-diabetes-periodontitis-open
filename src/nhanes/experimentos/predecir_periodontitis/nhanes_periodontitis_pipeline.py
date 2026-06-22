"""
nhanes_periodontitis_pipeline.py
================================

Construye un dataset NHANES para invertir la pregunta principal:
predecir periodontitis moderada/grave a partir del resto de variables.

Target:
  PERIODONTITIS_TARGET = 1 si PERIO_MODERATE=1 o PERIO_SEVERE=1.

Bloque diferencial:
  DIABETES_STATUS = 1 si DIQ010=1 o LBXGH>=6.5.

Las variables periodontales usadas para construir el target se eliminan de
los predictores para evitar leakage.

Uso:
  python src/nhanes/experimentos/predecir_periodontitis/nhanes_periodontitis_pipeline.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
TEST_SIZE = 0.20

PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "nhanes_predecir_periodontitis"

BASE_PIPELINE_PATH = PROJECT_ROOT / "src" / "nhanes" / "nhanes_pipeline.py"
BASE_SPEC = importlib.util.spec_from_file_location("nhanes_pipeline_base", BASE_PIPELINE_PATH)
if BASE_SPEC is None or BASE_SPEC.loader is None:
    raise ImportError(f"No se pudo cargar el pipeline base NHANES desde {BASE_PIPELINE_PATH}")
base = importlib.util.module_from_spec(BASE_SPEC)
BASE_SPEC.loader.exec_module(base)


NUMERIC_COLS = [
    "RIDAGEYR",
    "INDFMPIR",
    "BMXBMI",
    "BMXWAIST",
    "ALQ130",
    "PAD680",
    "SLD010H",
    "BPXSY1",
    "LBXTC",
]

ORDINAL_COLS = [
    "DMDEDUC2",
    "SMK_STATUS",
    "HUQ010",
]

BINARY_COLS = [
    "RIAGENDR",
    "ALQ101",
    "PAQ650",
    "PAQ665",
    "BPQ020",
    "BPQ080",
    "BPQ100D",
    "BPQ050A",
    "MCQ010",
    "MCQ160E",
    "MCQ160A",
    "MCQ160L",
    "MCQ300C",
    "WHQ030_SP",
    "WHQ030_BP",
    "DEPRESSION",
    "DIABETES_STATUS",
]

PERIODONTAL_TARGET_SOURCES = [
    "PERIO_PD_MEAN",
    "PERIO_PD_MAX",
    "PERIO_LA_MEAN",
    "PERIO_LA_MAX",
    "PERIO_MODERATE",
    "PERIO_SEVERE",
]

DROP_AFTER_DERIVATION = [
    "SEQN",
    "DIQ010",
    "LBXGH",
    "LBXGLU",
    "WTMEC2YR",
] + PERIODONTAL_TARGET_SOURCES


def step(number: int, text: str) -> None:
    print(f"\n{'-' * 70}\n  ETAPA {number}: {text}\n{'-' * 70}", flush=True)


def derive_target_and_diabetes(df: pd.DataFrame) -> pd.DataFrame:
    step(5, "Target periodontal y bloque diabetes")

    if not {"PERIO_MODERATE", "PERIO_SEVERE"}.issubset(df.columns):
        raise ValueError("Faltan PERIO_MODERATE/PERIO_SEVERE para construir el target.")

    df = df.copy()
    df["PERIODONTITIS_TARGET"] = (
        (df["PERIO_MODERATE"] == 1) | (df["PERIO_SEVERE"] == 1)
    ).astype(float)

    diabetes_positive = (df["DIQ010"] == 1) | (df["LBXGH"] >= 6.5)
    diabetes_negative = (df["DIQ010"] == 2) & ((df["LBXGH"] < 6.5) | df["LBXGH"].isna())
    df["DIABETES_STATUS"] = np.nan
    df.loc[diabetes_positive, "DIABETES_STATUS"] = 1.0
    df.loc[diabetes_negative, "DIABETES_STATUS"] = 0.0

    n = len(df)
    n_periodontal = int(df["PERIODONTITIS_TARGET"].sum())
    n_diabetes = int(df["DIABETES_STATUS"].eq(1).sum())
    n_diabetes_missing = int(df["DIABETES_STATUS"].isna().sum())
    print(
        f"  Periodontitis moderada/grave: {n_periodontal:,} "
        f"({n_periodontal / n * 100:.1f}%)"
    )
    print(
        f"  Diabetes status positivo:     {n_diabetes:,} "
        f"({n_diabetes / n * 100:.1f}%)"
    )
    print(f"  Diabetes status ausente:      {n_diabetes_missing:,}")

    df.drop(columns=[c for c in DROP_AFTER_DERIVATION if c in df.columns], inplace=True)
    return df


def split_and_preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer]:
    step(6, "Split 80/20 y preprocesamiento")

    df = df[df["PERIODONTITIS_TARGET"].notna()].copy()
    X = df.drop(columns=["PERIODONTITIS_TARGET"])
    y = df["PERIODONTITIS_TARGET"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    numeric_cols = [c for c in NUMERIC_COLS if c in X_train.columns]
    ordinal_cols = [c for c in ORDINAL_COLS if c in X_train.columns]
    binary_cols = [c for c in BINARY_COLS if c in X_train.columns]

    print(f"  Numericas ({len(numeric_cols)}): {numeric_cols}")
    print(f"  Ordinales ({len(ordinal_cols)}): {ordinal_cols}")
    print(f"  Binarias  ({len(binary_cols)}): {binary_cols}")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "ord",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                ordinal_cols,
            ),
            (
                "binary",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]),
                binary_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_train_processed = pd.DataFrame(
        preprocessor.fit_transform(X_train),
        columns=preprocessor.get_feature_names_out(),
    )
    X_test_processed = pd.DataFrame(
        preprocessor.transform(X_test),
        columns=preprocessor.get_feature_names_out(),
    )

    print(f"  Train: {X_train_processed.shape} | Test: {X_test_processed.shape}")
    print(f"  Positivos train: {y_train.mean() * 100:.1f}%")
    print(f"  Positivos test : {y_test.mean() * 100:.1f}%")
    return X_train_processed, X_test_processed, y_train, y_test, preprocessor


def save_outputs(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
) -> None:
    step(7, "Guardado de artefactos")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "plots").mkdir(exist_ok=True)
    (OUTPUT_DIR / "models").mkdir(exist_ok=True)

    X_train.to_parquet(OUTPUT_DIR / "X_train.parquet", index=False)
    X_test.to_parquet(OUTPUT_DIR / "X_test.parquet", index=False)
    y_train.to_frame("PERIODONTITIS_TARGET").to_parquet(OUTPUT_DIR / "y_train.parquet", index=False)
    y_test.to_frame("PERIODONTITIS_TARGET").to_parquet(OUTPUT_DIR / "y_test.parquet", index=False)
    joblib.dump(preprocessor, OUTPUT_DIR / "preprocessor.pkl")

    metadata = {
        "target": "PERIODONTITIS_TARGET",
        "target_definition": "PERIO_MODERATE=1 or PERIO_SEVERE=1",
        "diabetes_predictor": "DIABETES_STATUS",
        "diabetes_definition": "DIQ010=1 or LBXGH>=6.5",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_test": float(y_test.mean()),
        "features": list(X_train.columns),
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
    }
    with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"  Guardado en: {OUTPUT_DIR}")


def main() -> None:
    print("\n" + "=" * 72)
    print("  NHANES - PIPELINE PARA PREDECIR PERIODONTITIS")
    print("=" * 72)

    df = base.load_and_merge()
    df = base.replace_missing_codes(df)
    df = base.derive_periodontal_features(df)
    df = base.initial_adjustments(df)
    df = derive_target_and_diabetes(df)

    X_train, X_test, y_train, y_test, preprocessor = split_and_preprocess(df)
    save_outputs(X_train, X_test, y_train, y_test, preprocessor)


if __name__ == "__main__":
    # Asegura que las rutas relativas usadas por el pipeline base se resuelven desde
    # la raiz del proyecto aunque el script se lance desde otro directorio.
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT))
    main()
