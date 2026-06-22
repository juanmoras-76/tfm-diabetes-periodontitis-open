"""Genera un catálogo Excel con los metadatos originales de SHARE Wave 8."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.io.stata import StataReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WAVE8_DIR = PROJECT_ROOT / "data/raw/share/sharew8_rel9-0-0_ALL_datasets_stata"
EASY_FILE = (
    PROJECT_ROOT
    / "data/raw/share/easySHARE_rel9-0-0_stata/easySHARE_rel9-0-0.dta"
)
OUTPUT_FILE = (
    PROJECT_ROOT / "data/excel/share/share_etiquetas_variables_valores.xlsx"
)

PIPELINE_VARIABLES = {
    "easySHARE_rel9-0-0.dta": {
        "mergeid", "wave", "female", "age", "isced1997_r", "bmi",
        "smoking", "ever_smoked", "br015_", "sphus", "eurod",
        "co007_", "hc002_mod",
    },
    "sharew8_rel9-0-0_ph.dta": {
        "mergeid", "ph006d5", "ph011d6", "ph006d1", "ph006d2",
        "ph006d3", "ph006d4", "ph006d6", "ph006d18", "ph006d20",
        "ph006d21", "ph011d1", "ph011d2",
    },
    "sharew8_rel9-0-0_hc.dta": {"mergeid", "hc010_", "hc884_"},
    "sharew8_rel9-0-0_br.dta": {"mergeid", "br039_", "br040_", "br016_"},
}


def extract_metadata(path: Path) -> tuple[list[dict], list[dict], dict]:
    with StataReader(path) as reader:
        variable_labels = reader.variable_labels()
        value_labels = reader.value_labels()
        variables = list(reader._varlist)
        label_sets = list(reader._lbllist)
        nobs = int(reader._nobs)

    if len(variables) != len(label_sets):
        raise RuntimeError(f"Metadata inconsistente en {path.name}")

    variable_rows = []
    value_rows = []
    pipeline_variables = PIPELINE_VARIABLES.get(path.name, set())

    for position, (variable, label_set) in enumerate(
        zip(variables, label_sets), start=1
    ):
        variable_label = variable_labels.get(variable, "")
        used = variable in pipeline_variables
        variable_rows.append({
            "archivo_dta": path.name,
            "posicion_en_dta": position,
            "variable_original": variable,
            "etiqueta_variable_exacta": variable_label,
            "conjunto_etiquetas_valores": label_set,
            "utilizada_en_pipeline": "Sí" if used else "No",
        })

        if label_set:
            for value, value_label in value_labels.get(label_set, {}).items():
                value_rows.append({
                    "archivo_dta": path.name,
                    "variable_original": variable,
                    "etiqueta_variable_exacta": variable_label,
                    "conjunto_etiquetas_valores": label_set,
                    "valor_original": value,
                    "etiqueta_valor_exacta": value_label,
                })

    module_row = {
        "archivo_dta": path.name,
        "numero_registros_dta": nobs,
        "numero_variables_dta": len(variables),
        "numero_etiquetas_valor_extraidas": len(value_rows),
    }
    return variable_rows, value_rows, module_row


def format_worksheet(worksheet) -> None:
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions
    for cells in worksheet.columns:
        width = min(
            max(len(str(cell.value)) if cell.value is not None else 0 for cell in cells)
            + 2,
            75,
        )
        worksheet.column_dimensions[cells[0].column_letter].width = width


def main() -> None:
    files = [EASY_FILE] + sorted(WAVE8_DIR.glob("*.dta"), key=lambda p: p.name.lower())
    missing = [path for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(missing[0])

    variable_rows = []
    value_rows = []
    module_rows = []

    for index, path in enumerate(files, start=1):
        print(f"[{index:02d}/{len(files):02d}] {path.name}")
        variables, values, module = extract_metadata(path)
        variable_rows.extend(variables)
        value_rows.extend(values)
        module_rows.append(module)

    variables_df = pd.DataFrame(variable_rows)
    values_df = pd.DataFrame(value_rows)
    modules_df = pd.DataFrame(module_rows)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = OUTPUT_FILE.with_name(f"{OUTPUT_FILE.stem}.tmp.xlsx")
    if temp_file.exists():
        temp_file.unlink()

    with pd.ExcelWriter(temp_file, engine="openpyxl") as writer:
        modules_df.to_excel(writer, sheet_name="modulos", index=False)
        variables_df.to_excel(writer, sheet_name="variables_todas", index=False)
        values_df.to_excel(writer, sheet_name="valores_todos", index=False)
        for worksheet in writer.sheets.values():
            format_worksheet(worksheet)

    temp_file.replace(OUTPUT_FILE)
    used = int((variables_df["utilizada_en_pipeline"] == "Sí").sum())
    print(f"\nGuardado: {OUTPUT_FILE}")
    print(f"Módulos: {len(modules_df):,}")
    print(f"Variables: {len(variables_df):,}")
    print(f"Etiquetas de valores: {len(values_df):,}")
    print(f"Variables utilizadas en el pipeline: {used:,}")


if __name__ == "__main__":
    main()
