"""
Genera un anexo LaTeX con graficos exploratorios de los cuatro datasets.

Los graficos se construyen desde los parquet procesados usados por los modelos,
reconstruyendo la escala original de las variables cuando el pipeline aplico
estandarizacion u otras transformaciones reversibles.

Uso:
  python scripts/generar_anexo_exploracion_datos.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"
OUTPUT_DIR = PROCESSED / "eda_anexo"
LATEX_DIR = REPO / "docs" / "LATEX"
ANEXO_PATH = LATEX_DIR / "anexos" / "exploracion_datos.tex"

RANDOM_SEED = 42
PLOT_SAMPLE = 80000

DATASETS = {
    "brfss": {
        "label": "BRFSS",
        "age": "_AGE80",
        "adiposity": "BMI",
        "health": "GENHLTH",
        "oral": [],
    },
    "esdea": {
        "label": "ESdE",
        "age": "EDADa",
        "adiposity": "BMI",
        "health": "C1",
        "oral": ["C4", "I14", "I17_2", "I17_4", "I17_5", "I17_7"],
    },
    "share": {
        "label": "SHARE",
        "age": "age",
        "adiposity": "bmi",
        "health": "sphus",
        "oral": ["dentist_12m"],
    },
    "nhanes": {
        "label": "NHANES",
        "age": "RIDAGEYR",
        "adiposity": "BMXBMI",
        "health": "HUQ010",
        "oral": [
            "PERIO_PD_MEAN",
            "PERIO_PD_MAX",
            "PERIO_LA_MEAN",
            "PERIO_LA_MAX",
            "PERIO_MODERATE",
            "PERIO_SEVERE",
        ],
    },
}


VARIABLE_LABELS = {
    # BRFSS
    "_AGE80": "Edad",
    "BMI": "IMC",
    "PHYSHLTH": "Mala salud física",
    "MENTHLTH": "Mala salud mental",
    "AVEDRNK3": "Consumo medio de alcohol",
    "EDUCA": "Nivel educativo",
    "INCOME3": "Ingresos",
    "GENHLTH": "Salud general autopercibida",
    "CHOLCHK3": "Control de colesterol",
    "_PACAT3": "Actividad física",
    "CHECKUP1": "Revisión médica reciente",
    "EMPLOY1_2.0": "Trabajador autónomo",
    "EMPLOY1_3.0": "Sin empleo reciente",
    "EMPLOY1_4.0": "Sin empleo prolongado",
    "EMPLOY1_5.0": "Ama/o de casa",
    "EMPLOY1_6.0": "Estudiante",
    "EMPLOY1_7.0": "Jubilación",
    "EMPLOY1_8.0": "No puede trabajar",
    "_SMOKER3_2.0": "Exfumador",
    "_SMOKER3_3.0": "Fumador ocasional",
    "_SMOKER3_4.0": "Nunca fumador",
    "SEXVAR": "Sexo",
    "EXERANY2": "Ejercicio reciente",
    "DRNKANY6": "Consumo de alcohol",
    "ADDEPEV3": "Depresión diagnosticada",
    "CVDINFR4": "Infarto previo",
    "CHCKDNY2": "Enfermedad renal",
    "HAVARTH4": "Artritis",
    "ASTHMA3": "Asma",
    "BPHIGH6": "Hipertensión",
    "TOLDHI3": "Colesterol alto",
    "_PASTRNG": "Ejercicio de fuerza",
    "_RFDRHV8": "Consumo intensivo de alcohol",
    "_TOTINDA": "Inactividad física",
    "MEDCOST1": "Barrera económica sanitaria",
    "PERSDOC3": "Médico personal",
    "CHOLMED3": "Medicación colesterol",
    # ESdE
    "EDADa": "Edad",
    "CMD1": "Alcohol medio diario",
    "NIVEST": "Nivel educativo",
    "CLASE_PR": "Clase social",
    "C1": "Salud general autopercibida",
    "O2": "Actividad física en tiempo libre",
    "R1": "Alcohol últimos 12 meses",
    "R3": "Consumo intensivo de alcohol",
    "I1": "Consulta médico de familia",
    "I14": "Consulta dental",
    "C4": "Salud bucodental autopercibida",
    "Q1_2": "Hipertensión",
    "Q1_3": "Colesterol alto",
    "Q1_4": "Infarto",
    "SEXOa": "Sexo",
    "CUADROS_DEPRESIVOS": "Síntomas depresivos",
    "C5a_1": "Tensión alta",
    "C5a_2": "Infarto",
    "C5a_6": "Artrosis",
    "C5a_10": "Asma",
    "C5a_15": "Colesterol alto",
    "C5a_21": "Depresión",
    "C5a_24": "Ictus",
    "C5a_30": "Problemas de riñón",
    "K3_12a": "Medicación antihipertensiva",
    "K3_18a": "Medicación colesterol",
    "M3_1": "Barrera económica médica",
    "M3_2": "Barrera económica dental",
    "L1": "Vacunación gripe",
    "L6": "Medición colesterol",
    "I17_2": "Dientes/muelas extraídos",
    "I17_4": "Sangrado de encías",
    "I17_5": "Movilidad dental",
    "I17_7": "Dientes/muelas sin prótesis",
    # SHARE
    "age": "Edad",
    "bmi": "IMC",
    "eurod": "Síntomas depresivos",
    "doctor_visits": "Visitas médicas",
    "alcohol_units": "Unidades de alcohol",
    "isced1997_r": "Nivel educativo",
    "sphus": "Salud autopercibida",
    "co007_": "Comorbilidades acumuladas",
    "female": "Sexo femenino",
    "smoking": "Tabaquismo actual",
    "ever_smoked": "Tabaquismo previo",
    "vigorous": "Actividad vigorosa",
    "moderate_act": "Actividad moderada",
    "alcohol": "Consumo de alcohol",
    "hta": "Hipertensión",
    "colesterol_dx": "Colesterol alto",
    "infarto": "Infarto",
    "enf_pulmonar": "Enfermedad pulmonar",
    "artritis": "Artritis",
    "ictus": "Ictus",
    "irc": "Enfermedad renal",
    "afect_dx": "Trastorno afectivo",
    "med_hta": "Medicación antihipertensiva",
    "med_colesterol": "Medicación colesterol",
    "flu_vaccine": "Vacuna gripe",
    "dentist_12m": "Dentista últimos 12 meses",
    # NHANES
    "RIDAGEYR": "Edad",
    "INDFMPIR": "Ingresos relativos",
    "BMXBMI": "IMC",
    "BMXWAIST": "Cintura",
    "BPXSY1": "Presión sistólica",
    "LBXTC": "Colesterol total",
    "ALQ130": "Bebidas por día de consumo",
    "PAD680": "Tiempo sedentario",
    "SLD010H": "Horas de sueño",
    "PERIO_PD_MEAN": "Sondaje periodontal medio",
    "PERIO_PD_MAX": "Sondaje periodontal máximo",
    "PERIO_LA_MEAN": "Pérdida de inserción media",
    "PERIO_LA_MAX": "Pérdida de inserción máxima",
    "DMDEDUC2": "Nivel educativo",
    "SMK_STATUS": "Tabaquismo",
    "HUQ010": "Salud general autopercibida",
    "RIAGENDR": "Sexo",
    "ALQ101": "Consumo de alcohol anual",
    "PAQ650": "Actividad vigorosa",
    "PAQ665": "Actividad moderada",
    "BPQ020": "Hipertensión diagnosticada",
    "BPQ080": "Colesterol alto diagnosticado",
    "BPQ100D": "Medicación colesterol",
    "BPQ050A": "Medicación antihipertensiva",
    "MCQ010": "Asma",
    "MCQ160E": "Infarto",
    "MCQ160A": "Artritis",
    "MCQ160L": "Enfermedad hepatica",
    "MCQ300C": "Antecedente familiar diabetes",
    "WHQ030_SP": "Autopercepción de peso",
    "WHQ030_BP": "Intento de perder peso",
    "PERIO_MODERATE": "Periodontitis moderada",
    "PERIO_SEVERE": "Periodontitis severa",
}


PREFIX_LABELS = {
    "EMPLOY1_": "Situación laboral",
    "_SMOKER3_": "Tabaquismo",
}


AXIS_LABELS = {
    "_AGE80": "Edad (años)",
    "EDADa": "Edad (años)",
    "age": "Edad (años)",
    "RIDAGEYR": "Edad (años)",
    "BMI": "IMC (kg/m²)",
    "bmi": "IMC (kg/m²)",
    "BMXBMI": "IMC (kg/m²)",
}


HEALTH_CATEGORY_LABELS = {
    ("brfss", "GENHLTH"): [
        (4, "Excelente"),
        (3, "Muy buena"),
        (2, "Buena"),
        (1, "Regular"),
        (0, "Mala"),
    ],
    ("esdea", "C1"): [
        (1, "Muy buena"),
        (2, "Buena"),
        (3, "Regular"),
        (4, "Mala"),
        (5, "Muy mala"),
    ],
    ("share", "sphus"): [
        (1, "Excelente"),
        (2, "Muy buena"),
        (3, "Buena"),
        (4, "Regular"),
        (5, "Mala"),
    ],
    ("nhanes", "HUQ010"): [
        (4, "Excelente"),
        (3, "Muy buena"),
        (2, "Buena"),
        (1, "Regular"),
        (0, "Mala"),
    ],
}


def variable_label(variable):
    if variable in VARIABLE_LABELS:
        return VARIABLE_LABELS[variable]
    for prefix, label in PREFIX_LABELS.items():
        if str(variable).startswith(prefix):
            return label
    return str(variable)


def variable_axis_label(variable):
    return AXIS_LABELS.get(variable, variable_label(variable))


def normalize_category_value(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if numeric.is_integer():
        return int(numeric)
    return numeric


def tex_escape(text):
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def tex_path(path):
    relative = path.relative_to(REPO).as_posix()
    return f"../../{relative}"


def get_pipeline_step(transformer, step_name):
    if hasattr(transformer, "named_steps"):
        return transformer.named_steps.get(step_name)
    return None


def coerce_numeric_if_possible(values):
    series = pd.Series(values)
    converted = pd.to_numeric(series, errors="coerce")
    if converted.notna().sum() == series.notna().sum():
        return converted
    return series


def reconstruct_original_scale(name, X):
    preprocessor_path = PROCESSED / name / "preprocessor.pkl"
    if not preprocessor_path.exists():
        return X.copy()

    preprocessor = joblib.load(preprocessor_path)
    reconstructed = pd.DataFrame(index=X.index)
    consumed_columns = set()

    for transformer_name, transformer, columns in preprocessor.transformers_:
        if transformer_name == "remainder" or transformer == "drop":
            continue
        columns = list(columns)

        if transformer_name == "num":
            available = [column for column in columns if column in X.columns]
            if not available:
                continue
            consumed_columns.update(available)
            values = X[available].to_numpy(dtype=float)
            scaler = get_pipeline_step(transformer, "s")
            if scaler is not None and hasattr(scaler, "inverse_transform"):
                values = scaler.inverse_transform(values)
            for idx, column in enumerate(available):
                reconstructed[column] = values[:, idx]

        elif transformer_name == "ord":
            available = [column for column in columns if column in X.columns]
            if not available:
                continue
            consumed_columns.update(available)
            values = X[available].to_numpy()
            encoder = get_pipeline_step(transformer, "e")
            if encoder is not None and hasattr(encoder, "inverse_transform"):
                values = encoder.inverse_transform(values)
            for idx, column in enumerate(available):
                reconstructed[column] = coerce_numeric_if_possible(values[:, idx]).to_numpy()

        elif transformer_name == "ohe":
            feature_names = list(transformer.get_feature_names_out(columns))
            if any(column not in X.columns for column in feature_names):
                continue
            consumed_columns.update(feature_names)
            for column in feature_names:
                reconstructed[column] = X[column]

        else:
            available = [column for column in columns if column in X.columns]
            consumed_columns.update(available)
            for column in available:
                reconstructed[column] = X[column]

    for column in X.columns:
        if column not in consumed_columns and column not in reconstructed.columns:
            reconstructed[column] = X[column]

    return reconstructed


def load_dataset(name):
    dataset_dir = PROCESSED / name
    X_train = pd.read_parquet(dataset_dir / "X_train.parquet")
    X_test = pd.read_parquet(dataset_dir / "X_test.parquet")
    y_train = pd.read_parquet(dataset_dir / "y_train.parquet").squeeze().astype(int)
    y_test = pd.read_parquet(dataset_dir / "y_test.parquet").squeeze().astype(int)
    X = pd.concat([X_train, X_test], ignore_index=True)
    y = pd.concat([y_train, y_test], ignore_index=True)
    df = reconstruct_original_scale(name, X)
    df["target"] = y.to_numpy()
    return df, len(X_train), len(X_test)


def sample_for_plot(df):
    if len(df) <= PLOT_SAMPLE:
        return df
    return df.sample(PLOT_SAMPLE, random_state=RANDOM_SEED)


def plot_summary(summary):
    path = OUTPUT_DIR / "eda_resumen_muestras.png"
    summary = summary.copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    colors = ["#3B6EA8", "#6B9E78", "#C9863A", "#8C6BB1"]

    axes[0].bar(summary["label"], summary["n_total"], color=colors)
    axes[0].set_title("Tamaño muestral final")
    axes[0].set_ylabel("Registros")
    axes[0].grid(axis="y", alpha=0.25)
    for i, value in enumerate(summary["n_total"]):
        axes[0].text(i, value, f"{value:,}".replace(",", "."), ha="center", va="bottom", fontsize=9)

    axes[1].bar(summary["label"], summary["positive_pct"], color=colors)
    axes[1].set_title("Proporción de clase positiva")
    axes[1].set_ylabel("Diabetes positiva (%)")
    axes[1].grid(axis="y", alpha=0.25)
    for i, value in enumerate(summary["positive_pct"]):
        axes[1].text(i, value, f"{value:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Resumen descriptivo de las muestras analizadas", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def prevalence_by_category(df, column):
    data = df[[column, "target"]].dropna().copy()
    if data.empty:
        return pd.DataFrame(columns=[column, "mean", "count"])
    unique_count = data[column].nunique(dropna=True)
    if unique_count > 12:
        data["_bin"] = pd.qcut(data[column], q=5, duplicates="drop")
        group_col = "_bin"
    else:
        group_col = column
    grouped = data.groupby(group_col, observed=True)["target"].agg(["mean", "count"]).reset_index()
    grouped[group_col] = grouped[group_col].astype(str)
    grouped = grouped[grouped["count"] >= 20]
    grouped = grouped.rename(columns={group_col: column})
    return grouped


def prevalence_by_bins(df, column, bins, labels, min_count=20):
    data = df[[column, "target"]].dropna().copy()
    if data.empty:
        return pd.DataFrame(columns=["group", "mean", "count"])
    data["group"] = pd.cut(
        data[column],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True,
    )
    grouped = data.groupby("group", observed=True)["target"].agg(["mean", "count"]).reset_index()
    grouped = grouped[grouped["count"] >= min_count].copy()
    grouped["group"] = grouped["group"].astype(str)
    return grouped


def fmt_pct_label(value):
    return f"{value:.1f}%".replace(".", ",")


def plot_prevalence_bars(ax, grouped, title, xlabel, color="#6B9E78"):
    x = np.arange(len(grouped))
    values = grouped["mean"].to_numpy() * 100
    ax.bar(x, values, color=color)
    ax.set_title(title)
    ax.set_ylabel("Prevalencia (%)")
    ax.set_xlabel(xlabel)
    ax.set_xticks(x)
    ax.set_xticklabels(grouped["group"], rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ymax = max(values.max() * 1.18, 5) if len(values) else 5
    ax.set_ylim(0, ymax)
    for i, value in enumerate(values):
        ax.text(i, value, fmt_pct_label(value), ha="center", va="bottom", fontsize=8)


def prevalence_for_display(name, column, prevalence):
    mapping = HEALTH_CATEGORY_LABELS.get((name, column))
    if mapping is None:
        result = prevalence.copy()
        result["display_label"] = result[column].astype(str)
        return result, "Categoría o quintil"

    working = prevalence.copy()
    working["_category_key"] = working[column].map(normalize_category_value)
    rows = []
    for code, label in mapping:
        match = working[working["_category_key"] == code]
        if match.empty:
            continue
        row = match.iloc[0].copy()
        row["display_label"] = label
        rows.append(row)

    if not rows:
        working["display_label"] = working[column].astype(str)
        return working, variable_label(column)

    return pd.DataFrame(rows), variable_label(column)


def plot_distributions(name, cfg, df):
    label = cfg["label"]
    age = cfg["age"]
    adiposity = cfg["adiposity"]
    health = cfg["health"]
    age_label = variable_label(age)
    adiposity_label = variable_label(adiposity)
    health_label = variable_label(health)
    data = sample_for_plot(df)
    path = OUTPUT_DIR / f"eda_{name}_distribuciones.png"

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    axes = axes.ravel()

    counts = df["target"].value_counts().sort_index()
    pct = counts / counts.sum() * 100
    axes[0].bar(["No diabetes", "Diabetes"], pct.reindex([0, 1]).fillna(0), color=["#6A8CAF", "#C65D4E"])
    axes[0].set_ylabel("% de registros")
    axes[0].set_title("Clase objetivo")
    axes[0].grid(axis="y", alpha=0.25)
    for i, value in enumerate(pct.reindex([0, 1]).fillna(0)):
        axes[0].text(i, value, f"{value:.1f}%", ha="center", va="bottom", fontsize=9)

    age_prev = prevalence_by_bins(
        df,
        age,
        bins=[0, 40, 50, 60, 70, 80, np.inf],
        labels=["<40", "40-49", "50-59", "60-69", "70-79", "80+"],
    )
    plot_prevalence_bars(
        axes[1],
        age_prev,
        "Diabetes por grupo de edad",
        "Grupo de edad (años)",
    )

    bmi_prev = prevalence_by_bins(
        df,
        adiposity,
        bins=[0, 18.5, 25, 30, 35, np.inf],
        labels=["Bajo peso", "Normopeso", "Sobrepeso", "Obesidad I", "Obesidad II+"],
    )
    plot_prevalence_bars(
        axes[2],
        bmi_prev,
        "Diabetes por categoría de IMC",
        "Categoría de IMC",
    )

    prev = prevalence_by_category(df, health)
    prev, health_xlabel = prevalence_for_display(name, health, prev)
    x = np.arange(len(prev))
    axes[3].bar(x, prev["mean"] * 100, color="#6B9E78")
    axes[3].set_title(f"Diabetes según {health_label}")
    axes[3].set_ylabel("Prevalencia (%)")
    axes[3].set_xlabel(health_xlabel)
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(prev["display_label"], rotation=25, ha="right")
    axes[3].grid(axis="y", alpha=0.25)

    fig.suptitle(f"{label}: exploración descriptiva de variables principales", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def top_associations(df, max_vars=12):
    values = []
    y = df["target"]
    for col in df.columns:
        if col == "target":
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().sum() < 20:
            continue
        if series.nunique(dropna=True) <= 1:
            continue
        corr = series.corr(y)
        if pd.notna(corr):
            values.append((col, corr, abs(corr)))
    result = pd.DataFrame(values, columns=["variable", "correlation", "abs_correlation"])
    return result.sort_values("abs_correlation", ascending=False).head(max_vars)


def plot_associations(name, cfg, df):
    label = cfg["label"]
    path = OUTPUT_DIR / f"eda_{name}_asociaciones.png"
    assoc = top_associations(df)
    assoc = assoc.copy()
    assoc["label"] = assoc["variable"].map(variable_label)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    colors = ["#C65D4E" if value > 0 else "#6A8CAF" for value in assoc["correlation"]]
    ax.barh(assoc["label"], assoc["correlation"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"{label}: variables con mayor asociación lineal con la clase objetivo")
    ax.set_xlabel("Correlación con la etiqueta de diabetes")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    min_corr = float(assoc["correlation"].min())
    max_corr = float(assoc["correlation"].max())
    span = max(max_corr - min_corr, 0.12)
    pad = max(0.025, span * 0.18)
    ax.set_xlim(min_corr - pad, max_corr + pad)
    for i, value in enumerate(assoc["correlation"]):
        ha = "left" if value >= 0 else "right"
        offset = pad * 0.15 if value >= 0 else -pad * 0.15
        ax.text(value + offset, i, f"{value:+.3f}", va="center", ha=ha, fontsize=8, clip_on=False)
    plt.tight_layout(pad=1.2)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return path, assoc


def plot_nhanes_age_bmi_hexbin(df):
    path = OUTPUT_DIR / "eda_nhanes_edad_bmi_hexbin.png"
    age = df["RIDAGEYR"].to_numpy(dtype=float)
    bmi = df["BMXBMI"].to_numpy(dtype=float)
    target = df["target"].to_numpy()
    perio_severe = df["PERIO_SEVERE"].to_numpy()

    valid = np.isfinite(age) & np.isfinite(bmi) & np.isfinite(target) & np.isfinite(perio_severe)
    age = age[valid]
    bmi = bmi[valid]
    target = target[valid]
    perio_severe = perio_severe[valid]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True, sharey=True)
    panels = [
        (target, "Diabetes positiva", "Prevalencia de diabetes", 60),
        (perio_severe, "Periodontitis severa", "Prevalencia de periodontitis severa", 45),
    ]

    for ax, (values, title, colorbar_label, vmax) in zip(axes, panels):
        hb = ax.hexbin(
            age,
            bmi,
            C=values * 100,
            reduce_C_function=np.mean,
            gridsize=26,
            mincnt=8,
            cmap="YlOrRd",
            vmin=0,
            vmax=vmax,
        )
        ax.set_title(title)
        ax.set_xlabel("Edad (años)")
        ax.set_ylabel("IMC (kg/m²)")
        ax.grid(alpha=0.18)
        cbar = fig.colorbar(hb, ax=ax)
        cbar.set_label(f"{colorbar_label} (%)")

    fig.suptitle("NHANES: relación descriptiva entre edad, IMC, diabetes y periodontitis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def oral_delta(df, variables):
    rows = []
    for var in variables:
        if var not in df.columns:
            continue
        series = df[var]
        if series.nunique(dropna=True) <= 2 and set(series.dropna().unique()).issubset({0, 1}):
            prev0 = df.loc[series == 0, "target"].mean()
            prev1 = df.loc[series == 1, "target"].mean()
            n0 = int((series == 0).sum())
            n1 = int((series == 1).sum())
            if n0 >= 20 and n1 >= 20:
                rows.append((var, (prev1 - prev0) * 100, prev0 * 100, prev1 * 100))
        else:
            q_low = series.quantile(0.25)
            q_high = series.quantile(0.75)
            low = df.loc[series <= q_low, "target"]
            high = df.loc[series >= q_high, "target"]
            if len(low) >= 20 and len(high) >= 20:
                rows.append((var, (high.mean() - low.mean()) * 100, low.mean() * 100, high.mean() * 100))
    return pd.DataFrame(rows, columns=["variable", "delta_pp", "low_or_0", "high_or_1"])


def plot_oral(datasets):
    rows = []
    for name, cfg in DATASETS.items():
        if not cfg["oral"]:
            continue
        df = datasets[name]["df"]
        delta = oral_delta(df, cfg["oral"])
        delta["dataset"] = cfg["label"]
        rows.append(delta)
    data = pd.concat(rows, ignore_index=True)
    path = OUTPUT_DIR / "eda_salud_oral_periodontal.png"

    plot_labels = ["ESdE", "NHANES"]
    plot_data = data[data["dataset"].isin(plot_labels)].copy()

    min_delta = float(min(0, plot_data["delta_pp"].min()))
    max_delta = float(max(0, plot_data["delta_pp"].max()))
    span = max(max_delta - min_delta, 10)
    pad = max(1.0, span * 0.12)
    right_pad = max(4.5, span * 0.25)

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.5), sharex=True)
    for ax, dataset_label in zip(axes, plot_labels):
        subset = plot_data[plot_data["dataset"] == dataset_label].copy()
        subset = subset.sort_values("delta_pp")
        subset["label"] = subset["variable"].map(variable_label)
        colors = ["#6A8CAF" if value < 0 else "#C65D4E" for value in subset["delta_pp"]]
        ax.barh(subset["label"], subset["delta_pp"], color=colors, height=0.56)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(dataset_label)
        ax.set_xlabel("Diferencia de prevalencia (p.p.)")
        x_min = min_delta - pad
        x_max = max_delta + right_pad
        ax.set_xlim(x_min, x_max)
        ax.grid(axis="x", alpha=0.25)
        text_offset = pad * 0.16
        for idx, value in enumerate(subset["delta_pp"]):
            numeric_label = f"{value:+.1f}".replace(".", ",")
            label = f"{numeric_label} p.p."
            if value < 0:
                ax.text(text_offset, idx, label, va="center", ha="left", fontsize=8, clip_on=False)
            else:
                label_x = min(value + text_offset, x_max - text_offset)
                label_ha = "left" if label_x > value else "right"
                ax.text(label_x, idx, label, va="center", ha=label_ha, fontsize=8, clip_on=True)
    fig.suptitle("Variables orales o periodontales y diferencia descriptiva de prevalencia", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92], pad=1.4, w_pad=3.2)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return path


def summary_table(rows):
    def fmt_int_es(value):
        return f"{int(value):,}".replace(",", ".")

    def fmt_decimal_es(value, ndigits=1):
        return f"{float(value):.{ndigits}f}".replace(".", ",")

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\caption{Resumen de los datasets utilizados en la exploración descriptiva}",
        r"\label{tab:anexo-eda-resumen}",
        r"\begin{tabular}{|p{2.8cm}|r|r|r|r|}",
        r"\hline",
        r"\textbf{Dataset} & \textbf{Registros} & \textbf{Predictores} & \textbf{Positivos} & \textbf{Positivos (\%)}\\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['label']} & {fmt_int_es(row['n_total'])} & {row['n_features']} & "
            f"{fmt_int_es(row['n_positive'])} & {fmt_decimal_es(row['positive_pct'], 1)}\\\\"
        )
        lines.append(r"\hline")
    lines.extend([r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def figure_block(path, caption, label, width="0.92"):
    return "\n".join([
        r"\begin{figure}[H]",
        r"\centering",
        rf"\includegraphics[width={width}\textwidth]{{\detokenize{{{tex_path(path)}}}}}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{figure}",
        "",
    ])


def write_latex(summary, figures, assoc_tables, oral_path):
    lines = [
        "% Anexo generado por scripts/generar_anexo_exploracion_datos.py.",
        r"\section{Exploración descriptiva de los datasets}",
        r"\label{anexo:exploracion-datos}",
        "",
        "Este anexo recoge una exploración descriptiva de los datasets finales empleados por los modelos. "
        "Se utilizan los conjuntos de entrenamiento y prueba concatenados solo con finalidad descriptiva, pero las variables continuas se muestran en su escala original reconstruida, sin estandarización ni normalización. "
        "De este modo, los gráficos pueden interpretarse en unidades naturales, como edad en años o IMC en kg/m², manteniendo la misma población analizada en la etapa de modelado.",
        "",
        summary_table(summary),
        figure_block(
            figures["summary"],
            "Tamaño muestral y proporción de clase positiva por dataset.",
            "fig:anexo-eda-resumen-muestras",
        ),
    ]

    for name, cfg in DATASETS.items():
        label = cfg["label"]
        lines.extend([
            rf"\subsection{{{label}}}",
            f"Las figuras siguientes resumen la distribución de la etiqueta objetivo, la prevalencia de diabetes por grupos de edad y categorías de IMC, y la prevalencia de diabetes según una variable de salud general autopercibida o equivalente. La segunda figura muestra las variables con mayor asociación lineal absoluta con la etiqueta; esta lectura es puramente descriptiva y no implica causalidad.",
            "",
            figure_block(
                figures[name]["distributions"],
                f"{label}: distribución de clase y prevalencia de diabetes por edad, IMC y salud general autopercibida.",
                f"fig:anexo-eda-{name}-distribuciones",
            ),
        ])
        if name == "brfss":
            lines.extend([
                r"Conviene señalar que la prevalencia de diabetes por grupos de edad aumenta de forma sostenida hasta el grupo de 70 a 79 años y desciende ligeramente en el grupo de 80 o más. Este patrón no constituye una anomalía del gráfico, sino un fenómeno habitual en estudios transversales. Por un lado, la diabetes se asocia a una mayor mortalidad, de modo que entre las personas de mayor edad sobreviven proporcionalmente más individuos sin la enfermedad (mortalidad selectiva o agotamiento de susceptibles). Por otro lado, BRFSS es una encuesta a población no institucionalizada, por lo que los adultos más mayores y con peor estado de salud, frecuentemente en residencias o instituciones, quedan infrarrepresentados. A ello se añade que la variable de edad de BRFSS está topada en 80 años (\texttt{\_AGE80}), por lo que el último grupo agrupa un rango amplio y heterogéneo de edades. El descenso observado es, por tanto, esperable y coherente con la literatura epidemiológica.",
                "",
            ])
        lines.extend([
            figure_block(
                figures[name]["associations"],
                f"{label}: variables con mayor asociación descriptiva con la clase objetivo.",
                f"fig:anexo-eda-{name}-asociaciones",
            ),
        ])
        if name == "nhanes":
            lines.extend([
                "Como NHANES dispone de mediciones antropométricas y un examen periodontal clínico directo, se añade una visualización específica de la relación entre edad y adiposidad. El gráfico utiliza edad en años e IMC en kg/m². Cada celda hexagonal resume la proporción de personas con diabetes o con periodontitis severa dentro de esa zona del plano edad-IMC.",
                "",
                figure_block(
                    figures[name]["age_bmi_hexbin"],
                    "NHANES: prevalencia descriptiva de diabetes y periodontitis severa en el plano edad-IMC.",
                    "fig:anexo-eda-nhanes-edad-bmi-hexbin",
                    width="0.95",
                ),
            ])

    lines.extend([
        r"\subsection{Variables orales y periodontales}",
        "La figura final resume, para ESdE y NHANES, la diferencia descriptiva de prevalencia de diabetes entre categorías de cada variable oral o periodontal. En variables binarias se compara la presencia frente a la ausencia; en variables continuas se compara el cuartil superior frente al cuartil inferior. BRFSS no aparece porque no dispone de un bloque oral activo en el escenario final considerado, y SHARE se omite en esta comparación gráfica porque solo aporta una variable oral indirecta.",
        "",
        figure_block(
            oral_path,
            "Diferencia descriptiva de prevalencia asociada a variables orales o periodontales.",
            "fig:anexo-eda-salud-oral-periodontal",
            width="0.95",
        ),
    ])

    ANEXO_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ANEXO_PATH.parent.mkdir(parents=True, exist_ok=True)

    datasets = {}
    summary = []
    figures = {}
    assoc_tables = {}

    for name, cfg in DATASETS.items():
        df, n_train, n_test = load_dataset(name)
        datasets[name] = {"df": df, "n_train": n_train, "n_test": n_test}
        summary.append({
            "dataset": name,
            "label": cfg["label"],
            "n_total": len(df),
            "n_train": n_train,
            "n_test": n_test,
            "n_features": df.shape[1] - 1,
            "n_positive": int(df["target"].sum()),
            "positive_pct": float(df["target"].mean() * 100),
        })
        dist_path = plot_distributions(name, cfg, df)
        assoc_path, assoc = plot_associations(name, cfg, df)
        figures[name] = {"distributions": dist_path, "associations": assoc_path}
        assoc_tables[name] = assoc

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUTPUT_DIR / "eda_resumen_muestras.csv", index=False)
    figures["summary"] = plot_summary(summary_df)
    oral_path = plot_oral(datasets)
    nhanes_age_bmi_path = plot_nhanes_age_bmi_hexbin(datasets["nhanes"]["df"])
    figures["nhanes"]["age_bmi_hexbin"] = nhanes_age_bmi_path
    write_latex(summary, figures, assoc_tables, oral_path)

    print(f"Figuras guardadas en: {OUTPUT_DIR}")
    print(f"Anexo LaTeX guardado en: {ANEXO_PATH}")


if __name__ == "__main__":
    main()
