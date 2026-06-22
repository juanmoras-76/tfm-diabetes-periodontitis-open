# NHANES: prediccion de periodontitis

Experimento independiente del analisis principal.

Pregunta:

- Variable objetivo: periodontitis moderada o grave derivada de NHANES (`PERIO_MODERATE = 1` o `PERIO_SEVERE = 1`).
- Predictores: resto de variables sociodemograficas, estilo de vida, comorbilidades, medicacion, estado de diabetes y mediciones clinicas.
- Modelo: solo EBM (`ExplainableBoostingClassifier`).

El bloque diferencial es `DIABETES_STATUS`, derivado como diabetes autodeclarada (`DIQ010 = 1`) o HbA1c compatible con diabetes (`LBXGH >= 6.5`).

Uso:

```powershell
python src/nhanes/experimentos/predecir_periodontitis/nhanes_periodontitis_pipeline.py
python src/nhanes/experimentos/predecir_periodontitis/nhanes_periodontitis_incremental_ebm.py
```

Salidas:

```text
data/processed/nhanes_predecir_periodontitis/
```

Este experimento no modifica el pipeline ni los modelos principales de NHANES.
