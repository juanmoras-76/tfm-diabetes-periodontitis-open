"""
Genera curvas de efecto por variable para el EBM optimizado de NHANES.

Uso:
  python scripts/generar_curvas_efecto_ebm.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATASET_DIR = Path("data/processed/nhanes")
OUTPUT_DIR = DATASET_DIR / "optimization" / "plots"
MODEL_PATH = DATASET_DIR / "optimization" / "models" / "EBM_optimized.pkl"
PREPROCESSOR_PATH = DATASET_DIR / "preprocessor.pkl"

DESCRIPTIONS = {
    "RIDAGEYR": "Edad",
    "BMXBMI": "IMC",
    "BMXWAIST": "Cintura",
    "LBXTC": "Colesterol total",
    "PERIO_LA_MEAN": "Pérdida media de inserción",
    "PERIO_PD_MEAN": "Profundidad media de sondaje",
    "PERIO_LA_MAX": "Pérdida máxima de inserción",
    "PERIO_PD_MAX": "Profundidad máxima de sondaje",
}

UNITS = {
    "RIDAGEYR": "años",
    "BMXBMI": "kg/m²",
    "BMXWAIST": "cm",
    "LBXTC": "mg/dL",
    "PERIO_LA_MEAN": "mm",
    "PERIO_PD_MEAN": "mm",
    "PERIO_LA_MAX": "mm",
    "PERIO_PD_MAX": "mm",
}


def numeric_scaler_map(preprocessor):
    for name, transformer, columns in preprocessor.transformers_:
        if name != "num":
            continue
        scaler = transformer.named_steps["s"]
        return {
            column: (float(mean), float(scale))
            for column, mean, scale in zip(columns, scaler.mean_, scaler.scale_)
        }
    return {}


def curve_xy(explanation_data):
    names = np.asarray(explanation_data["names"], dtype=float)
    scores = np.asarray(explanation_data["scores"], dtype=float)
    if len(names) == len(scores) + 1:
        x = (names[:-1] + names[1:]) / 2.0
    else:
        x = names[: len(scores)]
    return x, scores


def plot_features(model, preprocessor, features, output_path, title):
    explanation = model.explain_global()
    scaler_map = numeric_scaler_map(preprocessor)
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    axes = axes.ravel()

    for ax, feature in zip(axes, features):
        if feature not in model.term_names_:
            ax.axis("off")
            continue
        term_index = model.term_names_.index(feature)
        data = explanation.data(term_index)
        x, y = curve_xy(data)
        if feature in scaler_map:
            mean, scale = scaler_map[feature]
            x = x * scale + mean
        ax.plot(x, y, color="#3B6EA8", linewidth=2.0)
        ax.axhline(0, color="#777777", linewidth=0.9, linestyle="--")
        label = DESCRIPTIONS.get(feature, feature)
        unit = UNITS.get(feature)
        ax.set_title(f"{feature} ({label})", fontsize=10)
        ax.set_xlabel(unit if unit else "valor")
        ax.set_ylabel("Contribución EBM")
        ax.grid(alpha=0.22)

    for ax in axes[len(features):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    clinical = ["RIDAGEYR", "BMXBMI", "BMXWAIST"]
    periodontal = ["PERIO_LA_MEAN", "PERIO_PD_MEAN", "PERIO_LA_MAX", "PERIO_PD_MAX"]

    plot_features(
        model,
        preprocessor,
        clinical,
        OUTPUT_DIR / "ebm_effect_curves_nhanes_clinicas.png",
        "NHANES - EBM optimizado: curvas de efecto antropométricas",
    )
    plot_features(
        model,
        preprocessor,
        periodontal,
        OUTPUT_DIR / "ebm_effect_curves_nhanes_periodontales.png",
        "NHANES - EBM optimizado: curvas de efecto periodontales",
    )
    print(OUTPUT_DIR / "ebm_effect_curves_nhanes_clinicas.png")
    print(OUTPUT_DIR / "ebm_effect_curves_nhanes_periodontales.png")


if __name__ == "__main__":
    main()
