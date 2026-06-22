"""Añade al notebook SHARE una exploración reproducible de ph087d5."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from pandas.io.stata import StataReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks/05_explorar_share.ipynb"
PH_PATH = (
    PROJECT_ROOT
    / "data/raw/share/sharew8_rel9-0-0_ALL_datasets_stata/"
      "sharew8_rel9-0-0_ph.dta"
)
CELL_TAG = "share-ph087d5"


MARKDOWN = r"""
## Exploración adicional de `ph087d5`: dolor en boca o dientes

Esta sección examina `ph087d5` directamente desde el módulo de salud física de
SHARE Wave 8. La etiqueta de la variable y las etiquetas de sus valores se leen
de los metadatos del fichero Stata; no se traducen ni se reconstruyen
manualmente.

La etiqueta original es *Pain location: mouth/teeth*. Por tanto, es un indicador
de localización de dolor oral, no una medición clínica de periodontitis. Los
missing del sistema se separan de las respuestas explícitas *Don't know* y
*Refusal*, porque pueden corresponder a lógica de salto del cuestionario.

Se estudian la frecuencia de respuestas afirmativas, la no respuesta, la
prevalencia de diabetes para cada valor, la diferencia descriptiva entre grupos
y el patrón por edad. Se trata de un análisis descriptivo y no implica una
relación causal.
""".strip()


LOAD_AND_METADATA = r"""
from pathlib import Path
from pandas.io.stata import StataReader
from IPython.display import Markdown, display
from scipy.stats import chi2_contingency
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_share_root = Path.cwd()
if not (_share_root / "data").exists():
    _share_root = _share_root.parent

_share_ph_path = (
    _share_root
    / "data/raw/share/sharew8_rel9-0-0_ALL_datasets_stata/"
      "sharew8_rel9-0-0_ph.dta"
)
_share_easy_path = (
    _share_root
    / "data/raw/share/easySHARE_rel9-0-0_stata/easySHARE_rel9-0-0.dta"
)

with StataReader(_share_ph_path) as _reader:
    _variable_labels = _reader.variable_labels()
    _value_labels = _reader.value_labels()
    _variables = list(_reader._varlist)
    _label_sets = list(_reader._lbllist)

_ph087_index = _variables.index("ph087d5")
ph087d5_variable_label = _variable_labels["ph087d5"]
ph087d5_label_set = _label_sets[_ph087_index]
ph087d5_value_labels = _value_labels.get(ph087d5_label_set, {})

display(Markdown(f"**Etiqueta original de `ph087d5`:** {ph087d5_variable_label}"))
display(pd.DataFrame(
    [
        {"valor_original": value, "etiqueta_original": label}
        for value, label in ph087d5_value_labels.items()
    ]
))

share_ph087 = pd.read_stata(
    _share_ph_path,
    columns=["mergeid", "ph087d5", "ph006d5", "ph011d6"],
    convert_categoricals=False,
)

# Mismo target empleado por el pipeline SHARE.
_dx = share_ph087["ph006d5"].replace({value: np.nan for value in [-1, -2, -3, -7, -9]})
_med = share_ph087["ph011d6"].replace({value: np.nan for value in [-1, -2, -3, -7, -9]})
_positive = (_dx == 1) | (_med == 1)
_negative = (_dx == 0) & (_med != 1)
share_ph087["DIABETES"] = np.nan
share_ph087.loc[_positive, "DIABETES"] = 1
share_ph087.loc[_negative, "DIABETES"] = 0

_affirmative_codes = [
    value
    for value, label in ph087d5_value_labels.items()
    if str(label).strip().casefold() in {"yes", "selected"}
]
if len(_affirmative_codes) != 1:
    raise ValueError(
        "No se pudo identificar de forma unívoca el valor afirmativo de ph087d5 "
        f"a partir de las etiquetas Stata: {ph087d5_value_labels}"
    )
ph087d5_affirmative_code = _affirmative_codes[0]

_response = share_ph087["ph087d5"]
_system_missing_mask = _response.isna()
_explicit_nonresponse_mask = _response.notna() & (_response < 0)
_nonresponse_mask = _system_missing_mask | _explicit_nonresponse_mask
_valid_mask = ~_nonresponse_mask
_yes_mask = _response == ph087d5_affirmative_code

ph087d5_summary = pd.DataFrame([
    {
        "indicador": "Total de registros del módulo PH",
        "n": len(share_ph087),
        "porcentaje": 100.0,
    },
    {
        "indicador": "Respuesta afirmativa sobre el total",
        "n": int(_yes_mask.sum()),
        "porcentaje": 100 * _yes_mask.mean(),
    },
    {
        "indicador": "Respuesta afirmativa entre respuestas válidas",
        "n": int(_yes_mask.sum()),
        "porcentaje": 100 * _yes_mask.sum() / _valid_mask.sum(),
    },
    {
        "indicador": "Missing del sistema (posible lógica de salto)",
        "n": int(_system_missing_mask.sum()),
        "porcentaje": 100 * _system_missing_mask.mean(),
    },
    {
        "indicador": "No respuesta explícita (Don't know o Refusal)",
        "n": int(_explicit_nonresponse_mask.sum()),
        "porcentaje": 100 * _explicit_nonresponse_mask.mean(),
    },
    {
        "indicador": "Sin respuesta válida total",
        "n": int(_nonresponse_mask.sum()),
        "porcentaje": 100 * _nonresponse_mask.mean(),
    },
])
ph087d5_summary["porcentaje"] = ph087d5_summary["porcentaje"].round(2)
display(ph087d5_summary)
""".strip()


DISTRIBUTION_AND_DIABETES = r"""
def _ph087_exact_label(value):
    if pd.isna(value):
        return np.nan
    return ph087d5_value_labels.get(value, np.nan)


ph087d5_distribution = (
    share_ph087.groupby("ph087d5", dropna=False)
    .size()
    .rename("n")
    .reset_index()
)
ph087d5_distribution["etiqueta_original"] = ph087d5_distribution["ph087d5"].map(
    _ph087_exact_label
)
ph087d5_distribution["porcentaje_total"] = (
    100 * ph087d5_distribution["n"] / len(share_ph087)
).round(2)
display(ph087d5_distribution)

_analysis = share_ph087.copy()
_analysis["etiqueta_respuesta"] = _analysis["ph087d5"].map(_ph087_exact_label)
_analysis.loc[_analysis["ph087d5"].isna(), "etiqueta_respuesta"] = "Missing del sistema"

ph087d5_diabetes = (
    _analysis.groupby(["ph087d5", "etiqueta_respuesta"], dropna=False)
    .agg(
        registros=("mergeid", "size"),
        objetivo_conocido=("DIABETES", "count"),
        casos_diabetes=("DIABETES", "sum"),
        prevalencia_diabetes=("DIABETES", "mean"),
    )
    .reset_index()
)
ph087d5_diabetes["casos_diabetes"] = ph087d5_diabetes["casos_diabetes"].astype("Int64")
ph087d5_diabetes["prevalencia_diabetes_pct"] = (
    100 * ph087d5_diabetes.pop("prevalencia_diabetes")
).round(2)
display(ph087d5_diabetes)

_known = _analysis["DIABETES"].notna() & _valid_mask
_yes_known = _known & _yes_mask
_other_known = _known & ~_yes_mask
_prev_yes = share_ph087.loc[_yes_known, "DIABETES"].mean()
_prev_other = share_ph087.loc[_other_known, "DIABETES"].mean()

ph087d5_contrast = pd.DataFrame([{
    "prevalencia_diabetes_afirmativa_pct": round(100 * _prev_yes, 2),
    "prevalencia_diabetes_resto_validas_pct": round(100 * _prev_other, 2),
    "diferencia_puntos_porcentuales": round(100 * (_prev_yes - _prev_other), 2),
    "razon_prevalencias": round(_prev_yes / _prev_other, 3) if _prev_other else np.nan,
}])
display(ph087d5_contrast)

_contingency = pd.crosstab(_yes_mask[_known], share_ph087.loc[_known, "DIABETES"])
if _contingency.shape == (2, 2):
    _chi2, _pvalue, _, _ = chi2_contingency(_contingency)
    _n = _contingency.to_numpy().sum()
    _cramers_v = np.sqrt(_chi2 / _n)
    ph087d5_association = pd.DataFrame([{
        "chi_cuadrado": round(_chi2, 3),
        "p_valor": _pvalue,
        "v_de_cramer": round(_cramers_v, 3),
        "n": int(_n),
    }])
    display(ph087d5_association)
""".strip()


PROFILES_AND_PLOTS = r"""
share_easy_ph087 = pd.read_stata(
    _share_easy_path,
    columns=["mergeid", "wave", "age", "bmi", "female"],
    convert_categoricals=False,
)
share_easy_ph087 = share_easy_ph087[share_easy_ph087["wave"] == 8].copy()
share_easy_ph087 = share_easy_ph087.drop(columns="wave")
share_ph087_profile = share_ph087.merge(share_easy_ph087, on="mergeid", how="left")

share_ph087_profile["respuesta_afirmativa"] = (
    share_ph087_profile["ph087d5"] == ph087d5_affirmative_code
)
share_ph087_profile["respuesta_valida"] = (
    share_ph087_profile["ph087d5"].notna() & (share_ph087_profile["ph087d5"] >= 0)
)
share_ph087_profile["grupo_edad"] = pd.cut(
    share_ph087_profile["age"],
    bins=[49, 59, 69, 79, np.inf],
    labels=["50-59", "60-69", "70-79", "80+"],
)

ph087d5_by_age = (
    share_ph087_profile[share_ph087_profile["respuesta_valida"]]
    .groupby("grupo_edad", observed=False)
    .agg(
        respuestas_validas=("respuesta_afirmativa", "size"),
        respuestas_afirmativas=("respuesta_afirmativa", "sum"),
        porcentaje_afirmativo=("respuesta_afirmativa", "mean"),
        prevalencia_diabetes=("DIABETES", "mean"),
    )
    .reset_index()
)
ph087d5_by_age["porcentaje_afirmativo"] = (
    100 * ph087d5_by_age["porcentaje_afirmativo"]
).round(2)
ph087d5_by_age["prevalencia_diabetes_pct"] = (
    100 * ph087d5_by_age.pop("prevalencia_diabetes")
).round(2)
display(ph087d5_by_age)

_plot_valid = ph087d5_diabetes[
    ph087d5_diabetes["ph087d5"].notna() & (ph087d5_diabetes["ph087d5"] >= 0)
].copy()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

axes[0].bar(
    ph087d5_distribution["etiqueta_original"].fillna("Missing del sistema"),
    ph087d5_distribution["porcentaje_total"],
    color="#5B7FA3",
)
axes[0].set_title("Distribución de respuestas")
axes[0].set_ylabel("Porcentaje del total (%)")
axes[0].tick_params(axis="x", rotation=25)

axes[1].bar(
    _plot_valid["etiqueta_respuesta"],
    _plot_valid["prevalencia_diabetes_pct"],
    color="#C95D4B",
)
axes[1].set_title("Diabetes según respuesta")
axes[1].set_ylabel("Prevalencia de diabetes (%)")
axes[1].tick_params(axis="x", rotation=25)

axes[2].bar(
    ph087d5_by_age["grupo_edad"].astype(str),
    ph087d5_by_age["porcentaje_afirmativo"],
    color="#6E9E75",
)
axes[2].set_title("Respuesta afirmativa por edad")
axes[2].set_ylabel("Respuestas afirmativas (%)")
axes[2].set_xlabel("Grupo de edad")

for ax in axes:
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle(f"SHARE: {ph087d5_variable_label}", fontweight="bold")
fig.tight_layout()
plt.show()
""".strip()


def tagged_cell(cell_type: str, source: str):
    base = {
        "cell_type": cell_type,
        "id": uuid4().hex[:8],
        "metadata": {"tags": [CELL_TAG]},
        "source": source.splitlines(keepends=True),
    }
    if cell_type == "markdown":
        return base
    return {**base, "execution_count": None, "outputs": []}


def print_summary() -> None:
    with StataReader(PH_PATH) as reader:
        variable_labels = reader.variable_labels()
        value_labels = reader.value_labels()
        variables = list(reader._varlist)
        label_sets = list(reader._lbllist)

    index = variables.index("ph087d5")
    value_map = value_labels.get(label_sets[index], {})
    affirmative_codes = [
        value
        for value, label in value_map.items()
        if str(label).strip().casefold() in {"yes", "selected"}
    ]
    if len(affirmative_codes) != 1:
        raise ValueError(f"Valor afirmativo ambiguo para ph087d5: {value_map}")

    data = pd.read_stata(
        PH_PATH,
        columns=["ph087d5", "ph006d5", "ph011d6"],
        convert_categoricals=False,
    )
    response = data["ph087d5"]
    system_missing = response.isna()
    explicit_nonresponse = response.notna() & (response < 0)
    nonresponse = system_missing | explicit_nonresponse
    valid = ~nonresponse
    affirmative = response == affirmative_codes[0]

    dx = data["ph006d5"].replace({value: np.nan for value in [-1, -2, -3, -7, -9]})
    med = data["ph011d6"].replace({value: np.nan for value in [-1, -2, -3, -7, -9]})
    target = pd.Series(np.nan, index=data.index)
    target[(dx == 1) | (med == 1)] = 1
    target[(dx == 0) & (med != 1)] = 0

    print(f"Etiqueta exacta: {variable_labels['ph087d5']}")
    print(f"Etiquetas de valores: {value_map}")
    print(f"Respuesta afirmativa sobre total: {100 * affirmative.mean():.2f}%")
    print(
        "Respuesta afirmativa entre válidas: "
        f"{100 * affirmative.sum() / valid.sum():.2f}%"
    )
    print(
        "Missing del sistema: "
        f"n={int(system_missing.sum())}, {100 * system_missing.mean():.2f}%"
    )
    print(
        "Don't know/Refusal: "
        f"n={int(explicit_nonresponse.sum())}, "
        f"{100 * explicit_nonresponse.mean():.2f}%"
    )
    print(
        "Sin respuesta válida total: "
        f"n={int(nonresponse.sum())}, {100 * nonresponse.mean():.2f}%"
    )
    for value, label in value_map.items():
        mask = (response == value) & target.notna()
        prevalence = 100 * target[mask].mean() if mask.any() else np.nan
        print(
            f"Diabetes para {value}={label}: n={int(mask.sum())}, "
            f"prevalencia={prevalence:.2f}%"
        )


def main() -> None:
    for name, source in [
        ("LOAD_AND_METADATA", LOAD_AND_METADATA),
        ("DISTRIBUTION_AND_DIABETES", DISTRIBUTION_AND_DIABETES),
        ("PROFILES_AND_PLOTS", PROFILES_AND_PLOTS),
    ]:
        compile(source, name, "exec")

    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    notebook["cells"] = [
        cell
        for cell in notebook["cells"]
        if CELL_TAG not in cell.get("metadata", {}).get("tags", [])
    ]
    notebook["cells"].extend([
        tagged_cell("markdown", MARKDOWN),
        tagged_cell("code", LOAD_AND_METADATA),
        tagged_cell("code", DISTRIBUTION_AND_DIABETES),
        tagged_cell("code", PROFILES_AND_PLOTS),
    ])
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"Actualizado: {NOTEBOOK_PATH}")
    print_summary()


if __name__ == "__main__":
    main()
