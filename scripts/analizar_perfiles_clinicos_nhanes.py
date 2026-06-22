"""
Genera perfiles clinicos NHANES centrados en periodontitis.

Usa exclusivamente test para resumir prevalencia observada y riesgo medio
predicho por el LightGBM calibrado. Es un analisis descriptivo exploratorio:
no estima causalidad ni prevalencias poblacionales ponderadas.

Uso:
  python scripts/analizar_perfiles_clinicos_nhanes.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROCESSED_DIR = Path("data/processed/nhanes")
OUTPUT_DIR = PROCESSED_DIR / "interpretability"
PROFILES_OUTPUT = OUTPUT_DIR / "nhanes_clinical_profiles.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "nhanes_clinical_profiles_summary.csv"
PAIRS_OUTPUT = OUTPUT_DIR / "nhanes_clinical_profile_pairs.csv"
PLOT_OUTPUT = OUTPUT_DIR / "nhanes_periodontitis_age_profiles.png"
PAIRS_PLOT_OUTPUT = OUTPUT_DIR / "nhanes_periodontitis_pairs_prevalence.png"


def restore_numeric_units(df, preprocessor):
    restored = df.copy()
    numeric = next(
        (transformer, columns)
        for name, transformer, columns in preprocessor.transformers_
        if name == "num"
    )
    pipeline, columns = numeric
    scaler = pipeline.named_steps["s"]
    restored[columns] = restored[columns] * scaler.scale_ + scaler.mean_
    return restored


def add_clinical_categories(df):
    result = df.copy()
    result["periodontal_status"] = np.select(
        [
            result["PERIO_SEVERE"] == 1,
            result["PERIO_MODERATE"] == 1,
        ],
        [
            "Grave",
            "Moderada",
        ],
        default="Sin moderada/grave",
    )
    result["has_periodontitis"] = np.where(
        (result["PERIO_MODERATE"] == 1) | (result["PERIO_SEVERE"] == 1),
        "Con periodontitis moderada/grave",
        "Sin periodontitis moderada/grave",
    )
    result["age_group"] = pd.cut(
        result["RIDAGEYR"],
        bins=[-np.inf, 44, 64, np.inf],
        labels=["20-44 años", "45-64 años", "≥65 años"],
    )
    result["bmi_group"] = pd.cut(
        result["BMXBMI"],
        bins=[-np.inf, 24.999, 29.999, np.inf],
        labels=["IMC <25", "IMC 25-29,9", "IMC ≥30"],
    )
    active = (result["PAQ650"] == 1) | (result["PAQ665"] == 1)
    result["physical_activity"] = np.where(
        active,
        "Actividad moderada o vigorosa",
        "Sin actividad moderada/vigorosa",
    )
    result["family_history"] = np.where(
        result["MCQ300C"] == 1,
        "Con antecedente familiar",
        "Sin antecedente familiar",
    )
    return result


def summarize_pairs(df):
    contexts = [
        ("Población completa", pd.Series(True, index=df.index)),
        ("Edad ≥65 años", df["RIDAGEYR"] >= 65),
        ("Obesidad: IMC ≥30", df["BMXBMI"] >= 30),
        (
            "Sin actividad moderada/vigorosa",
            df["physical_activity"] == "Sin actividad moderada/vigorosa",
        ),
        ("Con antecedente familiar", df["MCQ300C"] == 1),
        (
            "Obesidad y antecedente familiar",
            (df["BMXBMI"] >= 30) & (df["MCQ300C"] == 1),
        ),
    ]
    rows = []
    for context, mask in contexts:
        for periodontal_status, group in df[mask].groupby("has_periodontitis"):
            rows.append({
                "context": context,
                "periodontitis": periodontal_status,
                "n": len(group),
                "observed_diabetes_prevalence": group["diabetes"].mean(),
                "mean_calibrated_predicted_risk": group["predicted_risk"].mean(),
            })
    return pd.DataFrame(rows)


def summarize_profile(df, profile_name, dimensions):
    rows = []
    grouped = df.groupby(dimensions, observed=True, dropna=False)
    for values, group in grouped:
        if not isinstance(values, tuple):
            values = (values,)
        row = {
            "profile": profile_name,
            "n": len(group),
            "observed_diabetes_prevalence": group["diabetes"].mean(),
            "mean_calibrated_predicted_risk": group["predicted_risk"].mean(),
            "mean_age_years": group["RIDAGEYR"].mean(),
            "mean_bmi": group["BMXBMI"].mean(),
            "mean_perio_la_mm": group["PERIO_LA_MEAN"].mean(),
        }
        row.update(dict(zip(dimensions, values)))
        rows.append(row)
    return rows


def make_plot(summary):
    data = summary[summary["profile"] == "Periodontitis por edad"].copy()
    age_order = ["20-44 años", "45-64 años", "≥65 años"]
    perio_order = ["Sin moderada/grave", "Moderada", "Grave"]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    x = np.arange(len(age_order))
    width = 0.24
    colors = ["#4C78A8", "#F2A541", "#C44E52"]
    for index, periodontal_status in enumerate(perio_order):
        subset = (
            data[data["periodontal_status"] == periodontal_status]
            .set_index("age_group")
            .reindex(age_order)
        )
        ax.bar(
            x + (index - 1) * width,
            subset["observed_diabetes_prevalence"] * 100,
            width,
            label=periodontal_status,
            color=colors[index],
        )
    ax.set_xticks(x, age_order)
    ax.set_ylabel("Prevalencia observada de diabetes (%)")
    ax.set_title("NHANES: diabetes observada por edad y estado periodontal")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_OUTPUT, dpi=180)
    plt.close(fig)


def make_pairs_plot(pairs):
    context_order = [
        "Población completa",
        "Edad ≥65 años",
        "Obesidad: IMC ≥30",
        "Sin actividad mod./vigorosa",
        "Con antecedente familiar",
        "Obesidad y antecedente familiar",
    ]
    label_map = {
        "Sin actividad moderada/vigorosa": "Sin actividad mod./vigorosa",
    }
    data = pairs.copy()
    data["context"] = data["context"].replace(label_map)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = np.arange(len(context_order))
    width = 0.36
    series = {
        "Con periodontitis moderada/grave": "#C44E52",
        "Sin periodontitis moderada/grave": "#4C78A8",
    }
    for index, (status, color) in enumerate(series.items()):
        subset = (
            data[data["periodontitis"] == status]
            .set_index("context")
            .reindex(context_order)
        )
        offset = (index - 0.5) * width
        bars = ax.bar(
            x + offset,
            subset["observed_diabetes_prevalence"] * 100,
            width,
            label=status,
            color=color,
        )
        for bar, value in zip(bars, subset["observed_diabetes_prevalence"] * 100):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.6,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x, context_order, rotation=20, ha="right")
    ax.set_ylabel("Prevalencia observada de diabetes (%)")
    ax.set_title("NHANES: prevalencia de diabetes con y sin periodontitis moderada/grave por contexto")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PAIRS_PLOT_OUTPUT, dpi=180)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X_test = pd.read_parquet(PROCESSED_DIR / "X_test.parquet")
    y_test = pd.read_parquet(PROCESSED_DIR / "y_test.parquet").squeeze().astype(int)
    preprocessor = joblib.load(PROCESSED_DIR / "preprocessor.pkl")
    calibration_selected = pd.read_csv(PROCESSED_DIR.parent / "finalistas_calibration_selected.csv")
    selected_method = calibration_selected.query(
        "dataset == @PROCESSED_DIR.name and model == 'LightGBM'"
    )["method"].iloc[0]
    model_path = PROCESSED_DIR / "calibration" / "models" / f"LightGBM_{selected_method}_selected.pkl"
    model = joblib.load(model_path)
    predicted_risk = model.predict_proba(X_test)[:, 1]

    clinical = restore_numeric_units(X_test, preprocessor)
    clinical["diabetes"] = y_test.to_numpy()
    clinical["predicted_risk"] = predicted_risk
    clinical = add_clinical_categories(clinical)

    rows = []
    rows.extend(summarize_profile(clinical, "Gravedad periodontal", ["periodontal_status"]))
    rows.extend(summarize_profile(clinical, "Periodontitis por edad", ["age_group", "periodontal_status"]))
    rows.extend(summarize_profile(clinical, "Periodontitis por IMC", ["bmi_group", "periodontal_status"]))
    rows.extend(summarize_profile(clinical, "Periodontitis por actividad física", ["physical_activity", "periodontal_status"]))
    rows.extend(summarize_profile(clinical, "Periodontitis por antecedente familiar", ["family_history", "periodontal_status"]))
    profiles = pd.DataFrame(rows)
    profiles.to_csv(PROFILES_OUTPUT, index=False)

    summary = profiles[profiles["n"] >= 40].copy()
    summary.to_csv(SUMMARY_OUTPUT, index=False)
    pairs = summarize_pairs(clinical)
    pairs.to_csv(PAIRS_OUTPUT, index=False)
    make_plot(summary)
    make_pairs_plot(pairs)
    print(f"Perfiles completos: {PROFILES_OUTPUT}")
    print(f"Perfiles con n >= 40: {SUMMARY_OUTPUT}")
    print(f"Perfiles emparejados: {PAIRS_OUTPUT}")
    print(f"Gráfico: {PLOT_OUTPUT}")
    print(f"Gráfico emparejado: {PAIRS_PLOT_OUTPUT}")
    print("\nGRAVEDAD PERIODONTAL")
    print(
        profiles[profiles["profile"] == "Gravedad periodontal"][
            ["periodontal_status", "n", "observed_diabetes_prevalence", "mean_calibrated_predicted_risk"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
