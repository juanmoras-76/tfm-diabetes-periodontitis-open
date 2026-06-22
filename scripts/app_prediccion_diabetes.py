"""
Aplicación Streamlit para usar los tres modelos finalistas entrenados.

Uso:
  py -3.12 -m streamlit run scripts/app_prediccion_diabetes.py

Permite escoger BRFSS, ESdE, SHARE o NHANES, introducir un caso por
formulario o cargar un CSV, y devuelve la probabilidad estimada de diabetes
con LR, LightGBM y EBM. Las opciones del formulario son legibles para el
usuario; internamente se convierten a los códigos que espera cada pipeline.
"""

from __future__ import annotations

import io
import textwrap
import unicodedata
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASETS = ("brfss", "esdea", "share", "nhanes")
MODELS = ("LR", "LightGBM", "EBM")
BMI_FIELDS = {"BMI", "BMXBMI", "bmi"}

DATASET_LABELS = {
    "brfss": "BRFSS",
    "esdea": "ESdE",
    "share": "SHARE",
    "nhanes": "NHANES",
}

FIELD_LABELS = {
    "_AGE80": "Edad",
    "SEXVAR": "Sexo",
    "EDUCA": "Nivel educativo",
    "EMPLOY1": "Situación laboral",
    "INCOME3": "Ingresos del hogar",
    "EXERANY2": "Ejercicio reciente",
    "_SMOKER3": "Tabaquismo",
    "DRNKANY6": "Alcohol en el último mes",
    "GENHLTH": "Salud general autopercibida",
    "ADDEPEV3": "Depresión diagnosticada",
    "CVDINFR4": "Infarto previo",
    "CHCKDNY2": "Enfermedad renal",
    "PHYSHLTH": "Días de mala salud física",
    "MENTHLTH": "Días de mala salud mental",
    "HAVARTH4": "Artritis",
    "ASTHMA3": "Asma",
    "BPHIGH6": "Hipertensión",
    "TOLDHI3": "Colesterol alto",
    "CHOLCHK3": "Último control de colesterol",
    "_PACAT3": "Nivel de actividad física",
    "_PASTRNG": "Ejercicio de fuerza",
    "_RFDRHV8": "Consumo intensivo de alcohol",
    "_TOTINDA": "Actividad física total",
    "CHECKUP1": "Última revisión médica",
    "MEDCOST1": "Coste impidió atención médica",
    "PERSDOC3": "Médico personal",
    "AVEDRNK3": "Bebidas alcohólicas por día",
    "CHOLMED3": "Medicación para colesterol",
    "BMI": "IMC",
    "EDADa": "Edad",
    "SEXOa": "Sexo",
    "NIVEST": "Nivel educativo",
    "CLASE_PR": "Clase social",
    "O2": "Actividad física en tiempo libre",
    "Q1": "Tabaquismo",
    "R1": "Alcohol en los últimos 12 meses",
    "CMD1": "Consumo medio diario de alcohol",
    "R3": "Consumo intensivo de alcohol en una ocasión",
    "C1": "Salud general autopercibida",
    "CUADROS_DEPRESIVOS": "Cuadros depresivos activos",
    "C5a_1": "Hipertensión",
    "C5a_2": "Infarto",
    "C5a_6": "Artrosis",
    "C5a_10": "Asma",
    "C5a_15": "Colesterol alto",
    "C5a_21": "Depresión",
    "C5a_24": "Ictus",
    "C5a_30": "Problemas de riñón",
    "I1": "Última consulta al médico de familia",
    "K3_12a": "Medicinas para tensión arterial",
    "K3_18a": "Medicamentos para bajar el colesterol",
    "M3_1": "No recibió atención médica por motivos económicos",
    "M3_2": "No recibió atención dental por motivos económicos",
    "L1": "Vacunación de gripe",
    "L6": "Medición de colesterol en sangre",
    "C4": "Salud bucodental autopercibida",
    "I14": "Última consulta dental",
    "I17_2": "Dientes o muelas extraídos",
    "I17_4": "Sangrado de encías",
    "I17_5": "Movilidad dental",
    "I17_7": "Dientes o muelas ausentes sin prótesis",
    "female": "Sexo",
    "age": "Edad",
    "isced1997_r": "Nivel educativo ISCED",
    "bmi": "IMC",
    "smoking": "Fuma actualmente",
    "ever_smoked": "Ha fumado alguna vez",
    "sphus": "Salud autopercibida",
    "eurod": "Síntomas depresivos",
    "co007_": "Dificultad económica para llegar a fin de mes",
    "doctor_visits": "Visitas médicas en los últimos 12 meses",
    "vigorous": "Actividad vigorosa",
    "moderate_act": "Actividad moderada",
    "alcohol": "Consume alcohol",
    "alcohol_units": "Unidades de alcohol por semana",
    "hta": "Hipertensión",
    "colesterol_dx": "Colesterol diagnosticado",
    "infarto": "Infarto",
    "ictus": "Ictus",
    "enf_pulmonar": "Enfermedad pulmonar",
    "artritis": "Artritis",
    "irc": "Enfermedad renal crónica",
    "afect_dx": "Trastorno afectivo",
    "med_hta": "Medicación antihipertensiva",
    "med_colesterol": "Medicación para colesterol",
    "flu_vaccine": "Vacuna de gripe",
    "dentist_12m": "Dentista en los últimos 12 meses",
    "RIDAGEYR": "Edad",
    "RIAGENDR": "Sexo",
    "DMDEDUC2": "Nivel educativo",
    "INDFMPIR": "Ratio ingresos/pobreza",
    "BMXBMI": "IMC",
    "BMXWAIST": "Cintura",
    "BPXSY1": "Presión arterial sistólica",
    "LBXTC": "Colesterol total",
    "PAQ650": "Actividad vigorosa",
    "PAQ665": "Actividad moderada",
    "PAD680": "Tiempo sedentario",
    "ALQ101": "Alcohol en el último año",
    "ALQ130": "Bebidas alcohólicas por día",
    "BPQ020": "Hipertensión diagnosticada",
    "BPQ080": "Colesterol diagnosticado",
    "BPQ100D": "Medicación para colesterol",
    "BPQ050A": "Medicación antihipertensiva",
    "MCQ010": "Asma",
    "MCQ160E": "Infarto",
    "MCQ160A": "Artritis",
    "MCQ160L": "Enfermedad hepática",
    "MCQ300C": "Antecedente familiar de diabetes",
    "SLD010H": "Horas de sueño",
    "HUQ010": "Salud general autopercibida",
    "PERIO_PD_MEAN": "Sondaje periodontal medio",
    "PERIO_PD_MAX": "Sondaje periodontal máximo",
    "PERIO_LA_MEAN": "Pérdida de inserción media",
    "PERIO_LA_MAX": "Pérdida de inserción máxima",
    "PERIO_MODERATE": "Periodontitis moderada",
    "PERIO_SEVERE": "Periodontitis grave",
    "SMK_STATUS": "Tabaquismo",
    "WHQ030_SP": "Sobrepeso percibido",
    "WHQ030_BP": "Bajo peso percibido",
}

NUMBER_HELP = {
    "_AGE80": "Edad en años. En BRFSS el valor 80 agrupa 80 años o más.",
    "RIDAGEYR": "Edad en años.",
    "EDADa": "Edad en años.",
    "age": "Edad en años.",
    "BMI": "Índice de masa corporal en kg/m2.",
    "BMXBMI": "Índice de masa corporal en kg/m2.",
    "bmi": "Índice de masa corporal en kg/m2.",
    "BMXWAIST": "Perímetro de cintura en centímetros.",
    "BPXSY1": "Presión sistólica en mmHg.",
    "LBXTC": "Colesterol total.",
    "PHYSHLTH": "Número de días en los últimos 30 con mala salud física.",
    "MENTHLTH": "Número de días en los últimos 30 con mala salud mental.",
    "AVEDRNK3": "Promedio de bebidas alcohólicas por día de consumo.",
    "CMD1": "Variable derivada de consumo medio diario de alcohol semanal (lunes a domingo), con rango original de 0 a 300.",
    "doctor_visits": "Número de visitas al médico en los últimos 12 meses.",
    "eurod": "Escala de síntomas depresivos EURO-D.",
    "alcohol_units": "Unidades de alcohol por semana.",
    "INDFMPIR": "Relación ingresos/pobreza; valores más altos indican mayor renta relativa.",
    "ALQ130": "Promedio de bebidas alcohólicas por día de consumo.",
    "PAD680": "Minutos sedentarios en un día habitual.",
    "SLD010H": "Horas de sueño por noche.",
    "PERIO_PD_MEAN": "Profundidad media de sondaje periodontal, en milímetros.",
    "PERIO_PD_MAX": "Profundidad máxima de sondaje periodontal, en milímetros.",
    "PERIO_LA_MEAN": "Pérdida media de inserción periodontal, en milímetros.",
    "PERIO_LA_MAX": "Pérdida máxima de inserción periodontal, en milímetros.",
}

FIELD_HELP = {
    "_AGE80": "Edad declarada por la persona entrevistada. En BRFSS esta variable está topada: el valor 80 representa 80 años o más, no una edad exacta superior.",
    "RIDAGEYR": "Edad en años del participante en NHANES, limitada a personas adultas en el pipeline.",
    "EDADa": "Edad en años de la persona adulta entrevistada en ESdE.",
    "age": "Edad en años de la persona entrevistada en SHARE. El pipeline SHARE se centra en población de 50 años o más.",
    "SEXVAR": "Sexo del participante en BRFSS, recodificado para el modelo como categoría binaria.",
    "RIAGENDR": "Sexo del participante en NHANES, recodificado para el modelo como categoría binaria.",
    "SEXOa": "Sexo de la persona entrevistada en ESdE, recodificado para el modelo como categoría binaria.",
    "female": "Sexo de la persona entrevistada en SHARE. La variable original indica si la persona es mujer.",
    "EDUCA": "Máximo nivel educativo alcanzado en BRFSS. Resume posición educativa y se usa como indicador sociodemográfico.",
    "DMDEDUC2": "Máximo nivel educativo alcanzado en NHANES para adultos. Resume posición educativa y contexto socioeconómico.",
    "NIVEST": "Nivel de estudios de la persona adulta seleccionada en ESdE. Se usa como indicador educativo y socioeconómico.",
    "isced1997_r": "Nivel educativo armonizado en SHARE según la clasificación internacional ISCED-1997.",
    "INCOME3": "Categoría de ingresos del hogar en BRFSS. No es una cantidad exacta, sino un tramo de renta anual.",
    "INDFMPIR": "Cociente entre ingresos familiares y umbral de pobreza en NHANES. Un valor mayor indica mayor posición económica relativa; valores cercanos a 1 indican proximidad al umbral de pobreza.",
    "CLASE_PR": "Clase social de ESdE basada en la ocupación de la persona de referencia del hogar. No mide ingresos directamente; aproxima posición socioeconómica por tipo de ocupación.",
    "co007_": "Dificultad económica percibida por el hogar en SHARE para llegar a fin de mes. Valores más altos implican mayor facilidad económica.",
    "EMPLOY1": "Situación laboral declarada en BRFSS. Aporta información socioeconómica y de actividad laboral.",
    "BMI": "Índice de masa corporal calculado a partir de peso y altura. El modelo recibe IMC en kg/m2, pero el formulario pide peso y altura para calcularlo automáticamente.",
    "BMXBMI": "Índice de masa corporal de NHANES. El formulario lo calcula a partir de peso y altura para facilitar la entrada.",
    "bmi": "Índice de masa corporal de SHARE. El formulario lo calcula a partir de peso y altura para facilitar la entrada.",
    "BMXWAIST": "Perímetro de cintura en centímetros. Es una medida de adiposidad central y suele complementar al IMC.",
    "GENHLTH": "Salud general autopercibida en BRFSS. Es una valoración subjetiva de salud, no una medición clínica.",
    "C1": "Estado de salud percibido en los últimos 12 meses en ESdE. Es una valoración subjetiva de salud, no una medición clínica.",
    "sphus": "Salud autopercibida en SHARE. Es una valoración subjetiva de salud, no una medición clínica.",
    "HUQ010": "Salud general autopercibida en NHANES. Es una valoración subjetiva de salud, no una medición clínica.",
    "PHYSHLTH": "Número de días, en los últimos 30, en los que la salud física no fue buena.",
    "MENTHLTH": "Número de días, en los últimos 30, en los que la salud mental no fue buena.",
    "EXERANY2": "Indica si la persona realizó ejercicio o actividad física recreativa recientemente.",
    "_TOTINDA": "Indicador derivado de BRFSS sobre realización de actividad física total.",
    "_PACAT3": "Categoría resumen de actividad física en BRFSS. Distingue niveles de actividad según las recomendaciones del cuestionario.",
    "_PASTRNG": "Indica si la persona realiza ejercicios de fortalecimiento muscular.",
    "PAQ650": "Actividad física vigorosa en NHANES. Se refiere a actividades que aumentan mucho la respiración o el pulso.",
    "PAQ665": "Actividad física moderada en NHANES. Se refiere a actividades que aumentan algo la respiración o el pulso.",
    "PAD680": "Tiempo sedentario diario en minutos en NHANES. Resume el tiempo habitual sentado o reclinado durante un día.",
    "vigorous": "Actividad física vigorosa en SHARE, derivada de la frecuencia declarada.",
    "moderate_act": "Actividad física moderada en SHARE, derivada de la frecuencia declarada.",
    "O2": "Frecuencia con la que la persona realiza actividad física en su tiempo libre en ESdE. No se refiere a la actividad laboral, sino al ejercicio o deporte fuera del trabajo.",
    "_SMOKER3": "Estado de tabaquismo en BRFSS: fumador diario, fumador ocasional, exfumador o nunca fumador.",
    "SMK_STATUS": "Estado de tabaquismo en NHANES, derivado de haber fumado alguna vez y fumar actualmente.",
    "Q1": "Situación de tabaquismo en ESdE: fumador diario, ocasional, exfumador o nunca fumador.",
    "smoking": "Indica si la persona fuma actualmente en SHARE.",
    "ever_smoked": "Indica si la persona ha fumado alguna vez en SHARE.",
    "DRNKANY6": "Indica si la persona consumió alcohol en el último mes en BRFSS.",
    "_RFDRHV8": "Indicador derivado de BRFSS de consumo intensivo o de alto riesgo de alcohol.",
    "AVEDRNK3": "Promedio de bebidas alcohólicas por día de consumo en BRFSS.",
    "ALQ101": "Indica consumo de alcohol en el último año en NHANES.",
    "ALQ130": "Promedio de bebidas alcohólicas en los días de consumo en NHANES. En el pipeline, no bebedores se tratan como 0 bebidas/día.",
    "alcohol": "Indica si la persona consume alcohol en SHARE.",
    "alcohol_units": "Unidades de alcohol por semana en SHARE. En no bebedores se codifica como 0.",
    "R1": "Frecuencia de consumo de alcohol durante los últimos 12 meses en ESdE.",
    "R3": "Frecuencia de consumo de 5-6 o más bebidas alcohólicas estándar en una misma ocasión durante los últimos 12 meses en ESdE.",
    "CMD1": "Variable derivada de ESdE: consumo medio diario de alcohol semanal, calculado a partir de la semana de referencia. No es una pregunta directa del formulario.",
    "SLD010H": "Horas habituales de sueño por noche en NHANES.",
    "ADDEPEV3": "Diagnóstico previo de depresión en BRFSS.",
    "CUADROS_DEPRESIVOS": "Variable derivada de ESdE sobre prevalencia de cuadros depresivos activos. El pipeline agrupa cuadro depresivo mayor y otros cuadros depresivos como presencia de depresión.",
    "eurod": "Puntuación EURO-D de síntomas depresivos en SHARE. Valores más altos indican más síntomas.",
    "CVDINFR4": "Antecedente de infarto de miocardio en BRFSS.",
    "MCQ160E": "Infarto de miocardio declarado en NHANES.",
    "C5a_2": "Pregunta ESdE 'Ha padecido alguna vez: infarto de miocardio'.",
    "infarto": "Infarto declarado en SHARE.",
    "CHCKDNY2": "Enfermedad renal declarada en BRFSS.",
    "MCQ160L": "Enfermedad hepática declarada en NHANES.",
    "C5a_30": "Pregunta ESdE 'Ha padecido alguna vez: problemas de riñón'. Se utiliza como indicador de enfermedad renal.",
    "irc": "Enfermedad renal crónica declarada en SHARE.",
    "HAVARTH4": "Artritis declarada en BRFSS.",
    "MCQ160A": "Artritis declarada en NHANES.",
    "C5a_6": "Pregunta ESdE 'Ha padecido alguna vez: artrosis', excluyendo artritis.",
    "artritis": "Artritis declarada en SHARE.",
    "ASTHMA3": "Asma declarada en BRFSS.",
    "MCQ010": "Asma declarada en NHANES.",
    "C5a_10": "Pregunta ESdE 'Ha padecido alguna vez: asma', incluida asma alérgica.",
    "enf_pulmonar": "Enfermedad pulmonar crónica declarada en SHARE.",
    "BPHIGH6": "Hipertensión o tensión arterial alta declarada en BRFSS. El pipeline agrupa diagnóstico claro y situación borderline como presencia de hipertensión.",
    "BPQ020": "Hipertensión diagnosticada en NHANES.",
    "C5a_1": "Pregunta ESdE 'Ha padecido alguna vez: tensión alta'.",
    "hta": "Hipertensión declarada en SHARE.",
    "TOLDHI3": "Colesterol alto declarado en BRFSS.",
    "BPQ080": "Colesterol alto diagnosticado en NHANES.",
    "C5a_15": "Pregunta ESdE 'Ha padecido alguna vez: colesterol alto'.",
    "colesterol_dx": "Colesterol alto diagnosticado en SHARE.",
    "C5a_21": "Pregunta ESdE 'Ha padecido alguna vez: depresión'.",
    "C5a_24": "Pregunta ESdE 'Ha padecido alguna vez: ictus', incluyendo embolia, infarto cerebral o hemorragia cerebral.",
    "ictus": "Ictus declarado en SHARE.",
    "afect_dx": "Trastorno afectivo o emocional declarado en SHARE.",
    "MCQ300C": "Antecedente familiar de diabetes en NHANES. Indica si existe historia familiar de diabetes.",
    "WHQ030_SP": "Percepción de sobrepeso en NHANES. Es autopercepción, no medición antropométrica.",
    "WHQ030_BP": "Percepción de bajo peso en NHANES. Es autopercepción, no medición antropométrica.",
    "BPXSY1": "Primera medición de presión arterial sistólica en NHANES, expresada en mmHg.",
    "LBXTC": "Colesterol total medido en laboratorio en NHANES.",
    "CHOLCHK3": "Tiempo desde el último control de colesterol en BRFSS.",
    "CHECKUP1": "Tiempo desde la última revisión médica rutinaria en BRFSS.",
    "MEDCOST1": "Indica si el coste impidió recibir atención médica en BRFSS.",
    "PERSDOC3": "Indica si la persona tiene un médico personal o profesional sanitario de referencia en BRFSS.",
    "CHOLMED3": "Uso de medicación para reducir el colesterol en BRFSS.",
    "BPQ100D": "Uso de medicación para reducir el colesterol en NHANES.",
    "BPQ050A": "Uso de medicación para la tensión arterial en NHANES.",
    "K3_12a": "Medicinas para la tensión arterial consumidas en ESdE. Si la persona no entra en el listado de medicación, el pipeline lo interpreta como que no consume este medicamento.",
    "K3_18a": "Medicamentos para bajar el colesterol consumidos en ESdE. Si la persona no entra en el listado de medicación, el pipeline lo interpreta como que no consume este medicamento.",
    "med_hta": "Uso de medicación antihipertensiva en SHARE.",
    "med_colesterol": "Uso de medicación para colesterol en SHARE.",
    "M3_1": "Falta de atención sanitaria por motivos económicos en los últimos 12 meses: atención médica. En la pregunta original, 'No lo he necesitado' existe como categoría separada; en el modelo se agrupa con 'No' porque no representa una barrera sufrida.",
    "M3_2": "Falta de atención sanitaria por motivos económicos en los últimos 12 meses: atención dental. En la pregunta original, 'No lo he necesitado' existe como categoría separada; en el modelo se agrupa con 'No' porque no representa una barrera sufrida.",
    "I1": "Tiempo desde la última consulta al médico general o de familia en ESdE.",
    "L1": "Vacunación de la gripe en la última campaña en ESdE, recodificada como indicador binario.",
    "L6": "Medición del nivel de colesterol en sangre en ESdE, recodificada como indicador binario.",
    "doctor_visits": "Número de visitas médicas en SHARE durante los últimos 12 meses, capado en el pipeline para limitar valores extremos.",
    "flu_vaccine": "Vacunación frente a gripe en SHARE, usada como indicador de contacto/previsión sanitaria.",
    "C4": "Estado de salud bucodental autopercibido en ESdE. Es una valoración declarada por la persona, no una exploración dental clínica.",
    "I14": "Tiempo desde la última consulta al dentista, estomatólogo o higienista dental en ESdE.",
    "dentist_12m": "Visita al dentista en los últimos 12 meses en SHARE. Es un proxy de acceso o conducta dental, no un diagnóstico periodontal.",
    "I17_2": "Estado de dientes y muelas en ESdE: le han extraído dientes o muelas. Es información autorreferida.",
    "I17_4": "Estado de dientes y muelas en ESdE: le sangran las encías al cepillarse o espontáneamente. Es un indicador oral indirecto, no una medición periodontal clínica.",
    "I17_5": "Estado de dientes y muelas en ESdE: se le mueven los dientes o muelas. Es información autorreferida.",
    "I17_7": "Estado de dientes y muelas en ESdE: le faltan dientes o muelas que no han sido sustituidos por prótesis.",
    "PERIO_PD_MEAN": "Media de profundidad de sondaje periodontal en NHANES, en milímetros. Resume la profundidad media de bolsas periodontales.",
    "PERIO_PD_MAX": "Máximo de profundidad de sondaje periodontal en NHANES, en milímetros. Resume el peor valor observado.",
    "PERIO_LA_MEAN": "Media de pérdida de inserción periodontal en NHANES, en milímetros. Resume daño periodontal acumulado.",
    "PERIO_LA_MAX": "Máximo de pérdida de inserción periodontal en NHANES, en milímetros. Resume el peor valor observado.",
    "PERIO_MODERATE": "Indicador derivado de periodontitis moderada en NHANES según criterios clínicos a partir de las mediciones periodontales.",
    "PERIO_SEVERE": "Indicador derivado de periodontitis grave en NHANES según criterios clínicos a partir de las mediciones periodontales.",
}

# Solo se declaran las características cuyo nombre interno no coincide con la
# variable original. Para el resto, source_variables_for() usa el propio nombre.
SOURCE_VARIABLES = {
    "brfss": {
        "BMI": ("_BMI5",),
    },
    "esdea": {
        "BMI": ("N1", "N2"),
    },
    "share": {
        "doctor_visits": ("hc002_mod",),
        "vigorous": ("br015_",),
        "moderate_act": ("br016_",),
        "alcohol": ("br039_",),
        "alcohol_units": ("br040_",),
        "hta": ("ph006d2",),
        "colesterol_dx": ("ph006d3",),
        "infarto": ("ph006d1",),
        "ictus": ("ph006d4",),
        "enf_pulmonar": ("ph006d6",),
        "artritis": ("ph006d20",),
        "irc": ("ph006d21",),
        "afect_dx": ("ph006d18",),
        "med_hta": ("ph011d2",),
        "med_colesterol": ("ph011d1",),
        "flu_vaccine": ("hc884_",),
        "dentist_12m": ("hc010_",),
    },
    "nhanes": {
        "SMK_STATUS": ("SMQ020", "SMQ040"),
        "WHQ030_SP": ("WHQ030",),
        "WHQ030_BP": ("WHQ030",),
        "PERIO_PD_MEAN": ("OHX{diente}{PCD,PCM,PCS,PCP,PCL,PCA}",),
        "PERIO_PD_MAX": ("OHX{diente}{PCD,PCM,PCS,PCP,PCL,PCA}",),
        "PERIO_LA_MEAN": ("OHX{diente}{LAD,LAM,LAS,LAP,LAL,LAA}",),
        "PERIO_LA_MAX": ("OHX{diente}{LAD,LAM,LAS,LAP,LAL,LAA}",),
        "PERIO_MODERATE": (
            "OHX{diente}{PCD,PCS,PCP,PCA}",
            "OHX{diente}{LAD,LAS,LAP,LAA}",
        ),
        "PERIO_SEVERE": (
            "OHX{diente}{PCD,PCS,PCP,PCA}",
            "OHX{diente}{LAD,LAS,LAP,LAA}",
        ),
    },
}

NUMBER_CONFIG = {
    "_AGE80": {"min_value": 18.0, "max_value": 80.0, "step": 1.0, "format": "%.0f"},
    "RIDAGEYR": {"min_value": 20.0, "max_value": 100.0, "step": 1.0, "format": "%.0f"},
    "EDADa": {"min_value": 15.0, "max_value": 110.0, "step": 1.0, "format": "%.0f"},
    "age": {"min_value": 50.0, "max_value": 110.0, "step": 1.0, "format": "%.0f"},
    "BMI": {"min_value": 10.0, "max_value": 80.0, "step": 0.1, "format": "%.1f"},
    "BMXBMI": {"min_value": 10.0, "max_value": 80.0, "step": 0.1, "format": "%.1f"},
    "bmi": {"min_value": 10.0, "max_value": 80.0, "step": 0.1, "format": "%.1f"},
    "BMXWAIST": {"min_value": 40.0, "max_value": 200.0, "step": 0.1, "format": "%.1f"},
    "BPXSY1": {"min_value": 60.0, "max_value": 260.0, "step": 1.0, "format": "%.0f"},
    "PHYSHLTH": {"min_value": 0.0, "max_value": 30.0, "step": 1.0, "format": "%.0f"},
    "MENTHLTH": {"min_value": 0.0, "max_value": 30.0, "step": 1.0, "format": "%.0f"},
    "doctor_visits": {"min_value": 0.0, "max_value": 12.0, "step": 1.0, "format": "%.0f"},
    "eurod": {"min_value": 0.0, "max_value": 12.0, "step": 1.0, "format": "%.0f"},
    "alcohol_units": {"min_value": 0.0, "max_value": 50.0, "step": 1.0, "format": "%.0f"},
    "ALQ130": {"min_value": 0.0, "max_value": 25.0, "step": 1.0, "format": "%.0f"},
    "AVEDRNK3": {"min_value": 0.0, "max_value": 25.0, "step": 1.0, "format": "%.0f"},
    "PAD680": {"min_value": 0.0, "max_value": 1440.0, "step": 10.0, "format": "%.0f"},
    "SLD010H": {"min_value": 1.0, "max_value": 14.0, "step": 1.0, "format": "%.0f"},
}

SEX_MALE_1 = {"0": "Mujer", "1": "Hombre"}
SEX_FEMALE_1 = {"0": "Hombre", "1": "Mujer"}
YES_NO = {"0": "No", "1": "Sí"}

CATEGORY_LABELS = {
    ("brfss", "SEXVAR"): SEX_MALE_1,
    ("brfss", "EDUCA"): {
        "1": "Sin escolarización o infantil",
        "2": "Primaria",
        "3": "Secundaria incompleta",
        "4": "Secundaria completada",
        "5": "Estudios superiores no universitarios",
        "6": "Universidad o superior",
    },
    ("brfss", "INCOME3"): {
        "1": "Menos de 10.000 dólares",
        "2": "10.000 a 14.999 dólares",
        "3": "15.000 a 19.999 dólares",
        "4": "20.000 a 24.999 dólares",
        "5": "25.000 a 34.999 dólares",
        "6": "35.000 a 49.999 dólares",
        "7": "50.000 a 74.999 dólares",
        "8": "75.000 a 99.999 dólares",
        "9": "100.000 a 149.999 dólares",
        "10": "150.000 a 199.999 dólares",
        "11": "200.000 dólares o más",
    },
    ("brfss", "GENHLTH"): {
        "0": "Mala",
        "1": "Regular",
        "2": "Buena",
        "3": "Muy buena",
        "4": "Excelente",
    },
    ("brfss", "CHOLCHK3"): {
        "1": "En el último año",
        "2": "Entre 1 y 2 años",
        "3": "Entre 2 y 5 años",
        "4": "Hace más de 5 años",
        "5": "Nunca",
    },
    ("brfss", "_PACAT3"): {
        "1": "Muy activo",
        "2": "Activo",
        "3": "Actividad insuficiente",
        "4": "Inactivo",
    },
    ("brfss", "CHECKUP1"): {
        "1": "En el último año",
        "2": "Entre 1 y 2 años",
        "3": "Entre 2 y 5 años",
        "4": "Hace más de 5 años",
        "5": "Nunca",
    },
    ("brfss", "EMPLOY1"): {
        "1": "Trabaja por cuenta ajena",
        "2": "Autónomo",
        "3": "Desempleado 1 año o más",
        "4": "Desempleado menos de 1 año",
        "5": "Trabajo doméstico",
        "6": "Estudiante",
        "7": "Jubilado",
        "8": "No puede trabajar",
    },
    ("brfss", "_SMOKER3"): {
        "1": "Fumador diario",
        "2": "Fumador ocasional",
        "3": "Exfumador",
        "4": "Nunca fumador",
    },
    ("brfss", "_RFDRHV8"): {"0": "No", "1": "Sí, consumo intensivo"},
    ("brfss", "_TOTINDA"): {"0": "No realiza actividad física", "1": "Realiza actividad física"},
    ("brfss", "BPHIGH6"): {"0": "No", "1": "Sí o borderline"},
    ("brfss", "PERSDOC3"): {"0": "No tiene médico personal", "1": "Tiene médico personal"},
    ("esdea", "SEXOa"): SEX_MALE_1,
    ("esdea", "NIVEST"): {
        "02": "No sabe leer o escribir",
        "04": "Educación Primaria completa",
        "05": "Primera etapa de Secundaria",
        "06": "Bachillerato",
        "07": "Formación profesional de grado medio",
        "08": "Formación profesional de grado superior",
        "09": "Estudios universitarios o equivalentes",
    },
    ("esdea", "CLASE_PR"): {
        "1": "Directivos y profesionales universitarios",
        "2": "Pequeños directivos, diplomados o apoyo técnico",
        "3": "Ocupaciones intermedias o cuenta propia",
        "4": "Supervisores y técnicos cualificados",
        "5": "Cualificados del sector primario o semicualificados",
        "6": "Trabajadores no cualificados",
    },
    ("esdea", "C1"): {
        "1": "Muy bueno",
        "2": "Bueno",
        "3": "Regular",
        "4": "Malo",
        "5": "Muy malo",
    },
    ("esdea", "O2"): {
        "1": "No hago ejercicio; tiempo libre casi sedentario",
        "2": "Actividad física o deportiva ocasional",
        "3": "Actividad física varias veces al mes",
        "4": "Entrenamiento deportivo varias veces a la semana",
    },
    ("esdea", "Q1"): {
        "1": "Fumador diario",
        "2": "Fumador ocasional",
        "3": "Exfumador",
        "4": "Nunca fumador",
    },
    ("esdea", "R1"): {
        "01": "A diario o casi a diario",
        "02": "5-6 días por semana",
        "03": "3-4 días por semana",
        "04": "1-2 días por semana",
        "05": "2-3 días en un mes",
        "06": "Una vez al mes",
        "07": "Menos de una vez al mes",
        "08": "No en los últimos 12 meses; dejó de tomar alcohol",
        "09": "Nunca o solo unos sorbos para probarlo",
    },
    ("esdea", "R3"): {
        "01": "A diario o casi a diario",
        "02": "5-6 días por semana",
        "03": "3-4 días por semana",
        "04": "1-2 días por semana",
        "05": "2-3 días en un mes",
        "06": "Una vez al mes",
        "07": "Menos de una vez al mes",
        "08": "No en los últimos 12 meses",
        "09": "Nunca en toda mi vida",
    },
    ("esdea", "I1"): {
        "1": "En las últimas 4 semanas",
        "2": "Entre 4 semanas y 12 meses",
        "3": "Hace más de 12 meses",
        "4": "Nunca",
    },
    ("esdea", "I14"): {
        "1": "Hace 3 meses o menos",
        "2": "Hace más de 3 meses y menos de 6",
        "3": "Hace 6 meses o más pero menos de 12",
        "4": "Hace 12 meses o más",
        "5": "Nunca",
    },
    ("esdea", "C4"): {
        "1": "Muy bueno",
        "2": "Bueno",
        "3": "Regular",
        "4": "Malo",
        "5": "Muy malo",
    },
    ("esdea", "M3_1"): {
        "0": "No hubo barrera económica o no necesito atención médica",
        "1": "Sí, no recibió atención médica por motivos económicos",
    },
    ("esdea", "M3_2"): {
        "0": "No hubo barrera económica o no necesito atención dental",
        "1": "Sí, no recibió atención dental por motivos económicos",
    },
    ("share", "female"): SEX_FEMALE_1,
    ("share", "isced1997_r"): {
        "0": "Preprimaria o sin estudios",
        "1": "Primaria",
        "2": "Secundaria inferior",
        "3": "Secundaria superior",
        "4": "Postsecundaria no terciaria",
        "5": "Terciaria primera etapa",
        "6": "Terciaria avanzada",
    },
    ("share", "sphus"): {
        "1": "Excelente",
        "2": "Muy buena",
        "3": "Buena",
        "4": "Regular",
        "5": "Mala",
    },
    ("share", "co007_"): {
        "1": "Con gran dificultad",
        "2": "Con cierta dificultad",
        "3": "Con cierta facilidad",
        "4": "Con facilidad",
    },
    ("nhanes", "RIAGENDR"): SEX_MALE_1,
    ("nhanes", "DMDEDUC2"): {
        "1": "Menos de 9 cursos",
        "2": "Secundaria incompleta",
        "3": "Secundaria completada/GED",
        "4": "Estudios superiores no universitarios",
        "5": "Universidad o superior",
    },
    ("nhanes", "SMK_STATUS"): {
        "0": "Nunca fumador",
        "1": "Exfumador",
        "2": "Fumador actual",
    },
    ("nhanes", "HUQ010"): {
        "0": "Mala",
        "1": "Regular",
        "2": "Buena",
        "3": "Muy buena",
        "4": "Excelente",
    },
    ("nhanes", "WHQ030_SP"): {
        "0": "No se percibe con sobrepeso",
        "1": "Se percibe con sobrepeso",
    },
    ("nhanes", "WHQ030_BP"): {
        "0": "No se percibe con bajo peso",
        "1": "Se percibe con bajo peso",
    },
}

SECTION_RULES = [
    ("Sociodemografía", {
        "_AGE80", "RIDAGEYR", "EDADa", "age", "SEXVAR", "RIAGENDR", "SEXOa", "female",
        "EDUCA", "DMDEDUC2", "NIVEST", "isced1997_r", "INCOME3", "INDFMPIR",
        "CLASE_PR", "co007_", "EMPLOY1",
    }),
    ("Antropometría y salud general autopercibida", {
        "BMI", "BMXBMI", "bmi", "BMXWAIST", "GENHLTH", "C1", "sphus", "HUQ010",
        "PHYSHLTH", "MENTHLTH", "WHQ030_SP", "WHQ030_BP",
    }),
    ("Estilo de vida", {
        "EXERANY2", "_SMOKER3", "SMK_STATUS", "Q1", "smoking", "ever_smoked",
        "DRNKANY6", "_RFDRHV8", "AVEDRNK3", "ALQ101", "ALQ130", "alcohol",
        "alcohol_units", "R1", "R3", "CMD1", "O2", "_PACAT3", "_PASTRNG",
        "_TOTINDA", "PAQ650", "PAQ665", "PAD680", "SLD010H", "vigorous",
        "moderate_act",
    }),
    ("Comorbilidades", {
        "ADDEPEV3", "CVDINFR4", "CHCKDNY2", "HAVARTH4", "ASTHMA3", "BPHIGH6",
        "TOLDHI3", "BPQ020", "BPQ080", "MCQ010", "MCQ160E", "MCQ160A", "MCQ160L",
        "MCQ300C", "CUADROS_DEPRESIVOS", "C5a_1", "C5a_2", "C5a_6",
        "C5a_10", "C5a_15", "C5a_21", "C5a_24", "C5a_30", "hta", "colesterol_dx",
        "infarto", "ictus", "enf_pulmonar", "artritis", "irc", "afect_dx",
        "eurod",
    }),
    ("Acceso a atención médica y medicinas", {
        "CHOLCHK3", "CHECKUP1", "MEDCOST1", "PERSDOC3", "CHOLMED3", "BPQ100D",
        "BPQ050A", "K3_12a", "K3_18a", "M3_1", "M3_2", "L1", "L6",
        "doctor_visits", "med_hta", "med_colesterol", "flu_vaccine",
    }),
    ("Salud oral y periodontal", {
        "C4", "I14", "I17_2", "I17_4", "I17_5", "I17_7", "dentist_12m",
        "PERIO_PD_MEAN", "PERIO_PD_MAX", "PERIO_LA_MEAN", "PERIO_LA_MAX",
        "PERIO_MODERATE", "PERIO_SEVERE",
    }),
]


def get_pipeline_step(transformer, step_name):
    if not hasattr(transformer, "named_steps"):
        return None
    return transformer.named_steps.get(step_name)


def stringify_category(value):
    if isinstance(value, bytes):
        return value.decode("latin-1").strip()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def make_model_compatible(model):
    if model.__class__.__name__ == "LogisticRegression" and not hasattr(model, "multi_class"):
        model.multi_class = "auto"
    return model


def load_thresholds(dataset: str) -> dict[str, float]:
    thresholds = (
        pd.read_csv(PROCESSED_DIR / "finalistas_robust_evaluation.csv")
        .query("dataset == @dataset")
        .set_index("model")["threshold"]
        .astype(float)
        .to_dict()
    )
    missing_models = set(MODELS) - set(thresholds)
    if missing_models:
        raise ValueError(
            f"Faltan umbrales para {dataset}: "
            + ", ".join(sorted(missing_models))
        )
    return thresholds


@st.cache_resource(show_spinner=False)
def load_artifacts(dataset: str):
    if dataset not in DATASETS:
        raise ValueError(f"Dataset no soportado: {dataset}")

    dataset_dir = PROCESSED_DIR / dataset
    preprocessor_path = dataset_dir / "preprocessor.pkl"
    if not preprocessor_path.exists():
        raise FileNotFoundError(f"No existe {preprocessor_path}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        preprocessor = joblib.load(preprocessor_path)
        models = {
            model_name: make_model_compatible(joblib.load(
                dataset_dir / "optimization" / "models" / f"{model_name}_optimized.pkl"
            ))
            for model_name in MODELS
        }
        feature_columns = list(pd.read_parquet(dataset_dir / "X_train.parquet").columns)
        thresholds = load_thresholds(dataset)

    return preprocessor, models, thresholds, feature_columns


@st.cache_data(show_spinner=False)
def field_metadata(dataset: str) -> list[dict]:
    preprocessor, _, _, _ = load_artifacts(dataset)
    fields = []

    for transformer_name, transformer, columns in preprocessor.transformers_:
        if transformer == "drop" or transformer_name == "remainder":
            continue

        original_columns = list(columns)
        columns = list(original_columns)
        if not columns:
            continue

        imputer = get_pipeline_step(transformer, "i")
        encoder = get_pipeline_step(transformer, "e")
        statistics = list(getattr(imputer, "statistics_", [np.nan] * len(original_columns)))
        default_by_column = {
            column: statistics[index] if index < len(statistics) else np.nan
            for index, column in enumerate(original_columns)
        }

        categories_by_column = {}
        category_type_by_column = {}
        if encoder is not None and hasattr(encoder, "categories_"):
            categories_by_column = {
                column: [stringify_category(value) for value in categories]
                for column, categories in zip(original_columns, encoder.categories_)
            }
            category_type_by_column = {
                column: "string" if getattr(categories, "dtype", None).kind in {"O", "U", "S"} else "number"
                for column, categories in zip(original_columns, encoder.categories_)
            }

        for column in columns:
            default = default_by_column.get(column, np.nan)
            categories = categories_by_column.get(column)
            if transformer_name == "binary":
                categories = ["0", "1"]
                category_value_type = "number"
            else:
                category_value_type = category_type_by_column.get(column, "number")
            if categories is None and transformer_name in {"ord", "ohe"}:
                categories = []

            fields.append({
                "name": column,
                "label": FIELD_LABELS.get(column, column),
                "group": transformer_name,
                "kind": "numeric" if transformer_name == "num" else "categorical",
                "default": None if pd.isna(default) else stringify_category(default),
                "categories": categories,
                "category_value_type": category_value_type,
            })

    return fields


def option_label(dataset: str, field: dict, value: str) -> str:
    mapping = CATEGORY_LABELS.get((dataset, field["name"]))
    if mapping and value in mapping:
        return mapping[value]
    if field.get("categories") == ["0", "1"]:
        return YES_NO.get(value, value)
    return f"Categoría {value}"


def category_options(dataset: str, field: dict) -> list[tuple[str, str]]:
    return [(value, option_label(dataset, field, value)) for value in field.get("categories", [])]


def source_variables_for(dataset: str, field_name: str) -> tuple[str, ...]:
    return SOURCE_VARIABLES.get(dataset, {}).get(field_name, (field_name,))


def build_field_help(dataset: str, field: dict, extra: str | None = None) -> str:
    description = FIELD_HELP.get(
        field["name"],
        f"{field['label']} usada como predictor por el modelo para este dataset.",
    )
    parts = [description]

    numeric_note = NUMBER_HELP.get(field["name"])
    if field["kind"] == "numeric" and numeric_note and numeric_note != description:
        parts.append(numeric_note)

    if field["name"] in BMI_FIELDS:
        parts.append(
            "El formulario pide peso y altura para calcular automáticamente: "
            "IMC = peso en kg / (altura en metros al cuadrado)."
        )

    if extra:
        parts.append(extra)

    if field["kind"] == "categorical":
        options = category_options(dataset, field)
        if options:
            option_lines = "\n".join(
                f"- {label} (valor interno: {raw})"
                for raw, label in options
            )
            parts.append(
                "Opciones que ve el usuario en el formulario:\n"
                f"{option_lines}"
            )
            parts.append(
                "En un CSV se puede escribir la etiqueta visible o el valor interno."
            )
    else:
        parts.append(
            "Introduce el valor numérico en la unidad indicada; la app aplicará después "
            "el mismo preprocesamiento que se usó al entrenar el modelo."
        )

    source_variables = source_variables_for(dataset, field["name"])
    source_label = (
        "Variable original del dataset"
        if len(source_variables) == 1
        else "Variables originales del dataset"
    )
    source_names = ", ".join(f"`{name}`" for name in source_variables)
    parts.append(f"Variable interna del pipeline: `{field['name']}`.")
    parts.append(f"{source_label}: {source_names}.")
    return "\n\n".join(part for part in parts if part)


def value_to_text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("latin-1").strip()
    return str(value).strip()


def normalize_text(value) -> str:
    text = value_to_text(value).lower()
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def is_missing_input(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def decode_category_value(dataset: str, field: dict, value):
    if is_missing_input(value):
        return np.nan

    text = value_to_text(value)
    if text in field.get("categories", []):
        return text

    normalized = normalize_text(text)
    for raw, label in category_options(dataset, field):
        if normalized == normalize_text(label):
            return raw

    # Permitimos CSV exportados desde la app con formatos como "Hombre (1)".
    for raw, label in category_options(dataset, field):
        if normalized == normalize_text(f"{label} ({raw})"):
            return raw

    return text


def coerce_value(dataset: str, value, field: dict):
    if is_missing_input(value):
        return np.nan
    if field["kind"] == "numeric":
        return float(value_to_text(value).replace(",", "."))

    decoded = decode_category_value(dataset, field, value)
    if is_missing_input(decoded):
        return np.nan
    if field.get("category_value_type") == "number":
        return float(value_to_text(decoded).replace(",", "."))
    return value_to_text(decoded)


def bmi_from_weight_height(weight_kg, height_cm):
    if weight_kg in (None, "") or height_cm in (None, ""):
        return np.nan
    weight = float(str(weight_kg).replace(",", "."))
    height_m = float(str(height_cm).replace(",", ".")) / 100
    if height_m <= 0:
        return np.nan
    return weight / (height_m ** 2)


def default_weight_height_from_bmi(field: dict) -> tuple[float, float]:
    default_bmi = default_user_value("", field)
    default_height = 170.0
    default_weight = round(default_bmi * ((default_height / 100) ** 2), 1)
    return default_weight, default_height


def prepare_raw_frame(dataset: str, rows: list[dict]) -> pd.DataFrame:
    preprocessor, _, _, _ = load_artifacts(dataset)
    metadata = {field["name"]: field for field in field_metadata(dataset)}
    input_columns = list(getattr(preprocessor, "feature_names_in_", metadata.keys()))
    clean_rows = []

    for row in rows:
        clean = {}
        for column in input_columns:
            field = metadata.get(column)
            if field is None:
                clean[column] = np.nan
            else:
                value = row.get(column, "")
                if column in BMI_FIELDS and value in (None, ""):
                    value = bmi_from_weight_height(
                        row.get("peso_kg", row.get("Peso (kg)", "")),
                        row.get("altura_cm", row.get("Altura (cm)", "")),
                    )
                clean[column] = coerce_value(dataset, value, field)
        clean_rows.append(clean)

    return pd.DataFrame(clean_rows, columns=input_columns)


def ebm_local_explanation(dataset: str, model, one_row: pd.DataFrame, top_n: int = 12) -> list[dict]:
    local = model.explain_local(one_row)
    explanation = local.data(0)
    names = explanation["names"]
    scores = explanation["scores"]
    contributions = sorted(
        zip(names, scores), key=lambda item: abs(item[1]), reverse=True
    )[:top_n]
    return [
        {"feature": name, "label": ebm_feature_label(dataset, name), "contribution": float(score)}
        for name, score in contributions
    ]


def ebm_feature_label(dataset: str, feature_name: str) -> str:
    parts = feature_name.split(" x ")
    return " x ".join(ebm_single_feature_label(dataset, part) for part in parts)


def ebm_single_feature_label(dataset: str, feature_name: str) -> str:
    fields_by_name = {field["name"]: field for field in field_metadata(dataset)}

    field = fields_by_name.get(feature_name)
    if field is not None:
        return field["label"]

    candidates = [
        name for name in fields_by_name if feature_name.startswith(f"{name}_")
    ]
    if not candidates:
        return FIELD_LABELS.get(feature_name, feature_name)

    base_name = max(candidates, key=len)
    field = fields_by_name[base_name]
    category = feature_name[len(base_name) + 1:]
    try:
        category = stringify_category(float(category))
    except ValueError:
        pass
    category_label = (
        option_label(dataset, field, category)
        if category in (field.get("categories") or [])
        else category
    )
    return f"{field['label']} ({category_label})"


def predict(dataset: str, rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No hay registros para predecir.")
    if len(rows) > 5000:
        raise ValueError("Carga como máximo 5000 registros por predicción.")

    preprocessor, models, thresholds, feature_columns = load_artifacts(dataset)
    raw = prepare_raw_frame(dataset, rows)

    transformed = preprocessor.transform(raw)
    transformed = pd.DataFrame(
        transformed,
        columns=list(preprocessor.get_feature_names_out()),
        index=raw.index,
    )
    transformed = transformed.reindex(columns=feature_columns, fill_value=0)

    explain_local = len(rows) == 1

    result_rows = []
    for index in transformed.index:
        model_outputs = []
        one_row = transformed.loc[[index]]
        for model_name in MODELS:
            model = models[model_name]
            threshold = float(thresholds[model_name])
            probability = float(model.predict_proba(one_row)[:, 1][0])
            output = {
                "model": model_name,
                "probability": probability,
                "percent": probability * 100,
                "threshold": threshold,
                "threshold_percent": threshold * 100,
                "prediction": "Sí" if probability >= threshold else "No",
            }
            if explain_local and model_name == "EBM":
                output["explanation"] = ebm_local_explanation(dataset, model, one_row)
            model_outputs.append(output)
        result_rows.append({
            "row_number": int(index) + 1,
            "models": model_outputs,
        })

    return {
        "dataset": dataset,
        "dataset_label": DATASET_LABELS[dataset],
        "n_rows": len(rows),
        "results": result_rows,
    }


def section_for_field(field_name: str) -> str:
    for section, names in SECTION_RULES:
        if field_name in names:
            return section
    return "Otras variables"


def grouped_fields(dataset: str) -> dict[str, list[dict]]:
    grouped = {section: [] for section, _ in SECTION_RULES}
    grouped["Otras variables"] = []
    for field in field_metadata(dataset):
        grouped[section_for_field(field["name"])].append(field)
    return {section: fields for section, fields in grouped.items() if fields}


def default_user_value(dataset: str, field: dict):
    default = field.get("default")
    if field["kind"] == "categorical":
        options = [raw for raw, _ in category_options(dataset, field)]
        if default in options:
            return default
        return options[0] if options else ""
    if default is None:
        return 0.0
    return float(str(default).replace(",", "."))


def render_numeric_input(dataset: str, field: dict, key: str):
    value = default_user_value("", field)
    config = NUMBER_CONFIG.get(field["name"], {})
    kwargs = {
        "label": field["label"],
        "value": value,
        "step": config.get("step", 0.1),
        "format": config.get("format", "%.2f"),
        "help": build_field_help(dataset, field),
        "key": key,
    }
    for option in ("min_value", "max_value"):
        if option in config:
            kwargs[option] = config[option]
    return st.number_input(**kwargs)


def render_bmi_input(dataset: str, field: dict, key: str):
    default_weight, default_height = default_weight_height_from_bmi(field)

    weight = st.number_input(
        "Peso (kg)",
        min_value=30.0,
        max_value=250.0,
        value=default_weight,
        step=0.1,
        format="%.1f",
        help=build_field_help(dataset, field, "Peso corporal en kilogramos."),
        key=f"{key}_peso",
    )
    height = st.number_input(
        "Altura (cm)",
        min_value=100.0,
        max_value=230.0,
        value=default_height,
        step=0.5,
        format="%.1f",
        help=build_field_help(dataset, field, "Altura en centímetros."),
        key=f"{key}_altura",
    )
    bmi = bmi_from_weight_height(weight, height)
    if pd.isna(bmi):
        st.warning("Introduce peso y altura válidos para calcular el IMC.")
        return np.nan
    st.metric("IMC calculado", f"{bmi:.1f} kg/m2")
    return float(bmi)


def render_categorical_input(dataset: str, field: dict, key: str):
    options = [raw for raw, _ in category_options(dataset, field)]
    default = default_user_value(dataset, field)
    index = options.index(default) if default in options else 0
    return st.selectbox(
        field["label"],
        options,
        index=index,
        format_func=lambda raw: option_label(dataset, field, raw),
        help=build_field_help(dataset, field),
        key=key,
    )


def render_form(dataset: str) -> dict:
    values = {}
    for section, fields in grouped_fields(dataset).items():
        st.subheader(section)
        columns = st.columns(3)
        for idx, field in enumerate(fields):
            with columns[idx % 3]:
                key = f"{dataset}_{field['name']}"
                if field["name"] in BMI_FIELDS:
                    values[field["name"]] = render_bmi_input(dataset, field, key)
                elif field["kind"] == "numeric":
                    values[field["name"]] = render_numeric_input(dataset, field, key)
                else:
                    values[field["name"]] = render_categorical_input(dataset, field, key)
        st.divider()
    return values


def user_template_row(dataset: str) -> dict:
    row = {}
    for field in field_metadata(dataset):
        default = default_user_value(dataset, field)
        if field["name"] in BMI_FIELDS:
            weight, height = default_weight_height_from_bmi(field)
            row["Peso (kg)"] = weight
            row["Altura (cm)"] = height
        elif field["kind"] == "categorical":
            row[field["name"]] = option_label(dataset, field, default)
        else:
            row[field["name"]] = default
    return row


def template_csv(dataset: str) -> bytes:
    buffer = io.StringIO()
    pd.DataFrame([user_template_row(dataset)]).to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8-sig")


def result_table(result: dict) -> pd.DataFrame:
    rows = []
    for row in result["results"]:
        for model in row["models"]:
            rows.append({
                "Registro": row["row_number"],
                "Modelo": model["model"],
                "Probabilidad diabetes (%)": round(model["percent"], 1),
                "Umbral usado (%)": round(model["threshold_percent"], 1),
                "Clasificación": model["prediction"],
            })
    return pd.DataFrame(rows)


def display_results(result: dict):
    st.subheader("Resultado")
    st.caption(
        f"{result['dataset_label']}: {result['n_rows']} registro(s). "
        "La clasificación Sí/No usa el umbral de Youden guardado para cada modelo."
    )

    table = result_table(result)
    st.dataframe(table, use_container_width=True, hide_index=True)

    if result["n_rows"] == 1:
        cols = st.columns(len(MODELS))
        for col, model in zip(cols, result["results"][0]["models"]):
            col.metric(
                model["model"],
                f"{model['percent']:.1f} %",
                f"{model['prediction']} con umbral {model['threshold_percent']:.1f} %",
            )

        ebm_model = next(
            (model for model in result["results"][0]["models"] if model["model"] == "EBM"),
            None,
        )
        if ebm_model and ebm_model.get("explanation"):
            st.subheader("Factores principales en la predicción EBM")
            st.caption(
                "Lectura local del modelo para este registro: las barras rojas aumentan "
                "la probabilidad estimada de diabetes y las azules la reducen. "
                "No implica causalidad."
            )
            explanation = sorted(
                ebm_model["explanation"],
                key=lambda item: abs(item["contribution"]),
                reverse=True,
            )[:8]
            explanation = list(reversed(explanation))
            labels = [textwrap.fill(item["label"], width=28) for item in explanation]
            contributions = [item["contribution"] for item in explanation]
            colors = ["#C84D4D" if value >= 0 else "#3B82F6" for value in contributions]
            max_abs = max(max(abs(value) for value in contributions), 1e-6) if contributions else 1.0
            label_offset = max_abs * 0.04

            fig, ax = plt.subplots(figsize=(5.8, max(2.6, 0.32 * len(explanation) + 0.8)))
            fig.patch.set_facecolor("white")
            ax.set_facecolor("#FBFCFE")
            bars = ax.barh(labels, contributions, color=colors, edgecolor="none", height=0.64)
            ax.axvline(0, color="#2F3437", linewidth=1.0)
            ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
            ax.set_xlabel("Contribución al log-odds de EBM", fontsize=8)
            ax.set_title("Variables que más desplazan la predicción", fontsize=9, pad=8)
            ax.grid(axis="x", color="#D9DEE5", linewidth=0.7, alpha=0.7)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", labelsize=7)
            ax.tick_params(axis="x", labelsize=7)

            for bar, value in zip(bars, contributions):
                x_position = value + label_offset if value >= 0 else value - label_offset
                alignment = "left" if value >= 0 else "right"
                ax.text(
                    x_position,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:+.3f}",
                    va="center",
                    ha=alignment,
                    fontsize=7,
                    color="#2F3437",
                )

            for spine in ("top", "right", "left"):
                ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color("#B8C0CC")
            fig.subplots_adjust(left=0.38, right=0.95, top=0.84, bottom=0.2)
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)


def check_missing_files():
    missing = []
    for dataset in DATASETS:
        for model in MODELS:
            path = PROCESSED_DIR / dataset / "optimization" / "models" / f"{model}_optimized.pkl"
            if not path.exists():
                missing.append(path)

    if missing:
        raise FileNotFoundError("Faltan modelos: " + ", ".join(str(path) for path in missing))


def main():
    st.set_page_config(page_title="Predicción de diabetes", layout="wide")
    st.title("Predicción de diabetes")
    st.write(
        "Aplicación local para estimar la probabilidad de diabetes con los tres "
        "modelos finalistas del TFM: regresión logística, LightGBM y EBM."
    )
    st.info(
        "La salida es una estimación del modelo, no un diagnóstico clínico. "
        "Las variables se introducen en la escala original del pipeline."
    )

    check_missing_files()

    with st.sidebar:
        dataset = st.selectbox(
            "Tipo Formulario",
            DATASETS,
            format_func=lambda key: DATASET_LABELS[key],
        )
        mode = st.radio("Entrada", ["Formulario", "CSV"], horizontal=False)
        st.download_button(
            "Descargar plantilla CSV",
            data=template_csv(dataset),
            file_name=f"plantilla_{dataset}.csv",
            mime="text/csv",
        )

    st.caption(
        f"Tipo de formulario seleccionado: {DATASET_LABELS[dataset]}. "
        "Los desplegables muestran etiquetas legibles; la conversión a códigos se hace automáticamente. "
        "En el formulario, el IMC se calcula a partir de peso y altura antes de predecir."
    )
    if mode == "Formulario":
        row = render_form(dataset)
        if st.button("Calcular predicción", type="primary"):
            with st.spinner("Calculando predicciones..."):
                display_results(predict(dataset, [row]))
    else:
        uploaded = st.file_uploader(
            "Carga un CSV con las columnas de la plantilla",
            type=["csv"],
            help="Puedes usar valores descriptivos como Hombre, Mujer, Sí o No en las variables categóricas.",
        )
        if uploaded is not None:
            try:
                csv_df = pd.read_csv(uploaded)
                st.write("Vista previa del archivo")
                st.dataframe(csv_df.head(20), use_container_width=True)
                if st.button("Calcular predicciones del CSV", type="primary"):
                    with st.spinner("Calculando predicciones..."):
                        rows = csv_df.to_dict(orient="records")
                        display_results(predict(dataset, rows))
            except Exception as exc:
                st.error(f"No se pudo procesar el CSV: {exc}")


if __name__ == "__main__":
    main()
