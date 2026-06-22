"""
Calcula interpretabilidad SHAP para los LightGBM optimizados.

Uso:
  python scripts/analizar_interpretabilidad_shap.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


TOP_FEATURES = 15
DATASETS = ("brfss", "esdea", "share", "nhanes")
PROCESSED_DIR = Path("data/processed")
GLOBAL_OUTPUT = PROCESSED_DIR / "shap_feature_importance_all_datasets.csv"
CONCEPT_OUTPUT = PROCESSED_DIR / "shap_concept_importance_all_datasets.csv"

CONCEPT_MAP = {
    "_AGE80": "Edad", "EDADa": "Edad", "age": "Edad", "RIDAGEYR": "Edad",
    "BMI": "IMC", "bmi": "IMC", "BMXBMI": "IMC",
    "SEXVAR": "Sexo", "SEXOa": "Sexo", "female": "Sexo", "RIAGENDR": "Sexo",
    "INCOME3": "Situación económica", "CLASE_PR": "Situación económica",
    "co007_": "Situación económica", "INDFMPIR": "Situación económica",
    "GENHLTH": "Salud autopercibida", "C1": "Salud autopercibida",
    "sphus": "Salud autopercibida", "HUQ010": "Salud autopercibida",
    "_SMOKER3_2.0": "Tabaquismo", "_SMOKER3_3.0": "Tabaquismo",
    "_SMOKER3_4.0": "Tabaquismo", "Q1_2": "Tabaquismo", "Q1_3": "Tabaquismo",
    "Q1_4": "Tabaquismo", "smoking": "Tabaquismo", "ever_smoked": "Tabaquismo",
    "SMK_STATUS": "Tabaquismo",
    "PERIO_PD_MEAN": "Periodontitis", "PERIO_PD_MAX": "Periodontitis",
    "PERIO_LA_MEAN": "Periodontitis", "PERIO_LA_MAX": "Periodontitis",
    "PERIO_MODERATE": "Periodontitis", "PERIO_SEVERE": "Periodontitis",
    "I17_4": "Salud oral/periodontal", "I17_5": "Salud oral/periodontal",
    "dentist_12m": "Atención dental",
}

FEATURE_DESCRIPTIONS = {
    # BRFSS
    "CHOLMED3": "Medicación para reducir el colesterol",
    "GENHLTH": "Salud general autopercibida",
    "BPHIGH6": "Hipertensión arterial diagnosticada",
    "_AGE80": "Edad del participante, acotada a 80 años",
    "BMI": "Índice de masa corporal",
    "CHECKUP1": "Tiempo desde el último chequeo médico rutinario",
    "DRNKANY6": "Consumo de alcohol en los últimos 30 días",
    "CHOLCHK3": "Tiempo desde el último control de colesterol",
    "SEXVAR": "Sexo del participante",
    "PERSDOC3": "Disponibilidad de médico personal habitual",
    "EDUCA": "Nivel educativo",
    "INCOME3": "Categoría de ingresos del hogar",
    "_PASTRNG": "Cumplimiento de recomendaciones de fuerza muscular",
    "EXERANY2": "Actividad física o ejercicio en los últimos 30 días",
    "CHCKDNY2": "Enfermedad renal diagnosticada",
    # ESdE
    "EDADa": "Edad del participante",
    "R1": "Frecuencia de consumo de alcohol",
    "K3_12a": "Medicación antihipertensiva",
    "C1": "Salud general autopercibida",
    "K3_18a": "Medicación para reducir el colesterol",
    "I1": "Consulta médica reciente",
    "C5a_1": "Hipertensión arterial diagnosticada",
    "L1": "Vacunación antigripal en el último año",
    "L6": "Alguna vez se ha medido el colesterol",
    "SEXOa": "Sexo del participante",
    "C5a_15": "Colesterol alto diagnosticado",
    "NIVEST": "Nivel educativo",
    "CMD1": "Consumo medio diario de alcohol",
    "C4": "Salud bucodental autopercibida",
    # SHARE
    "doctor_visits": "Visitas médicas en los últimos 12 meses",
    "bmi": "Índice de masa corporal",
    "med_hta": "Medicación antihipertensiva",
    "med_colesterol": "Medicación para reducir el colesterol",
    "sphus": "Salud general autopercibida",
    "age": "Edad del participante",
    "female": "Sexo del participante",
    "alcohol_units": "Unidades de alcohol consumidas por semana",
    "dentist_12m": "Visita al dentista en los últimos 12 meses",
    "vigorous": "Actividad física vigorosa",
    "flu_vaccine": "Vacunación antigripal",
    "colesterol_dx": "Colesterol alto diagnosticado",
    "isced1997_r": "Nivel educativo según ISCED-1997",
    "alcohol": "Consumo de alcohol",
    "moderate_act": "Actividad física moderada",
    "co007_": "Dificultad económica para llegar a fin de mes",
    # NHANES
    "MCQ300C": "Antecedente familiar de diabetes",
    "HUQ010": "Salud general autopercibida",
    "RIDAGEYR": "Edad del participante",
    "BMXWAIST": "Circunferencia de cintura",
    "BPQ100D": "Medicación para reducir el colesterol",
    "LBXTC": "Colesterol total en suero",
    "BPQ050A": "Medicación antihipertensiva",
    "PERIO_LA_MEAN": "Pérdida media de inserción periodontal",
    "BPQ080": "Colesterol alto diagnosticado",
    "BMXBMI": "Índice de masa corporal",
    "BPXSY1": "Primera lectura de presión arterial sistólica",
    "ALQ130": "Promedio de bebidas en los días de consumo",
    "SMK_STATUS": "Estado de tabaquismo",
    "INDFMPIR": "Ratio entre ingresos familiares y umbral de pobreza",
    "PERIO_PD_MEAN": "Profundidad media de sondaje periodontal",
}

CONCEPT_DESCRIPTIONS = {
    "Edad": "Edad del participante",
    "IMC": "Índice de masa corporal",
    "Sexo": "Sexo del participante",
    "Situación económica": "Indicador socioeconómico disponible en cada encuesta",
    "Salud autopercibida": "Valoración general del propio estado de salud",
    "Tabaquismo": "Estado o antecedente de consumo de tabaco",
    "Periodontitis": "Conjunto de mediciones clínicas periodontales",
    "Salud oral/periodontal": "Indicadores autorreferidos de salud oral o periodontal",
    "Atención dental": "Utilización reciente de servicios odontológicos",
}


def describe_feature(feature):
    return FEATURE_DESCRIPTIONS.get(feature, feature)


def describe_concept(concept):
    return CONCEPT_DESCRIPTIONS.get(concept, FEATURE_DESCRIPTIONS.get(concept, concept))


def analyze_dataset(dataset):
    dataset_dir = PROCESSED_DIR / dataset
    output_dir = dataset_dir / "interpretability"
    output_dir.mkdir(parents=True, exist_ok=True)
    X_test = pd.read_parquet(dataset_dir / "X_test.parquet")
    shap_data = X_test
    model = joblib.load(dataset_dir / "optimization/models/LightGBM_optimized.pkl")
    explainer = shap.TreeExplainer(model)
    explanation = explainer(shap_data)
    values = explanation.values
    if values.ndim == 3:
        values = values[:, :, -1]
    importance = pd.DataFrame({
        "dataset": dataset,
        "feature": shap_data.columns,
        "mean_abs_shap": np.abs(values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance["rank"] = np.arange(1, len(importance) + 1)
    importance["normalized_importance"] = importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()
    importance["concept"] = importance["feature"].map(CONCEPT_MAP).fillna(importance["feature"])
    importance["description"] = importance["feature"].map(describe_feature)
    importance.to_csv(output_dir / "shap_feature_importance.csv", index=False)

    top = importance.head(TOP_FEATURES).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    labels = [
        f"{feature} ({describe_feature(feature)})"
        for feature in top["feature"]
    ]
    ax.barh(labels, top["mean_abs_shap"], color="#2F6B8A")
    ax.set_title(f"{dataset.upper()} - LightGBM optimizado")
    ax.set_xlabel("Importancia media |SHAP|")
    fig.tight_layout()
    fig.savefig(output_dir / "shap_importance_top15.png", dpi=180)
    plt.close(fig)
    print(f"  {dataset.upper():6} registros_test={len(shap_data):6} top={importance.iloc[0]['feature']}")
    return importance


def main():
    print("\nINTERPRETABILIDAD SHAP - LIGHTGBM OPTIMIZADO\n")
    frames = [analyze_dataset(dataset) for dataset in DATASETS]
    all_features = pd.concat(frames, ignore_index=True)
    all_features.to_csv(GLOBAL_OUTPUT, index=False)
    concepts = (
        all_features.groupby(["dataset", "concept"], as_index=False)["normalized_importance"]
        .sum()
        .sort_values(["dataset", "normalized_importance"], ascending=[True, False])
    )
    concepts["rank"] = concepts.groupby("dataset").cumcount() + 1
    concepts["description"] = concepts["concept"].map(describe_concept)
    concepts.to_csv(CONCEPT_OUTPUT, index=False)
    print(f"\nResultados: {GLOBAL_OUTPUT}")
    print(f"Conceptos armonizados: {CONCEPT_OUTPUT}")


if __name__ == "__main__":
    main()
