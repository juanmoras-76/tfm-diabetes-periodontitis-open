"""
share_pipeline.py
==================
Preprocesamiento SHARE Wave 8 (2019-2020).
Prediccion de diabetes mellitus tipo 2 en adultos europeos (50+).

Fuentes:
  easySHARE_rel9-0-0.dta       variables demograficas y estilo de vida armonizadas
  sharew8_rel9-0-0_ph.dta      enfermedades cronicas (target + comorbilidades)
  sharew8_rel9-0-0_hc.dta      atencion sanitaria (dentista, vacuna gripe)
  sharew8_rel9-0-0_br.dta      riesgos conductuales (alcohol)

Variable objetivo: DIABETES
  1 = ph006d5 == 1 OR ph011d6 == 1  (diagnostico o medicacion para diabetes)
  0 = ph006d5 == 0 AND ph011d6 != 1 (sin diagnostico ni medicacion)

Salida:
  data/processed/share  26 features (con dentist_12m como proxy de salud oral)

Equivalencias con ESdE 2023:
  EDADa      -> age              Sociodemografia
  SEXOa      -> female           Sociodemografia
  NIVEST     -> isced1997_r      Educacion
  CLASE_PR   -> co007_           Dificultad financiera / clase social
  BMI        -> bmi              Antropometria
  Q1         -> smoking          Tabaquismo actual
  R1/CMD1    -> alcohol          Consumo alcohol (si/no, br039_)
  R1/CMD1    -> alcohol_units    Unidades alcohol/semana (br040_, cap 50)
  O2         -> vigorous         Actividad fisica vigorosa
  O2         -> moderate_act     Actividad fisica moderada
  C1         -> sphus            Salud autopercibida
  CUADROS_DEP-> eurod            Depresion (EURO-D)
  C5a_1      -> hta              HTA diagnosticada (ph006d2)
  C5a_2      -> infarto          Infarto de miocardio (ph006d1)
  C5a_6      -> artritis         Artrosis/artritis (ph006d20)
  C5a_10     -> enf_pulmonar     Asma / enf. pulmonar cronica (ph006d6)
  C5a_24     -> ictus            Ictus/apoplejia (ph006d4)
  C5a_30     -> irc              Enf. renal cronica (ph006d21)
  C5a_21     -> afect_dx         Depresion / trastorno afectivo (aproximacion)
  K3_12a     -> med_hta          Medicacion HTA (ph011d2)
  K3_18a     -> med_colesterol   Medicacion colesterol (ph011d1)
  I1         -> doctor_visits    Visitas medico 12 meses (hc002_mod)
  L1         -> flu_vaccine      Vacuna gripe (hc884_)
  I14        -> dentist_12m      Visita dentista 12 meses (hc010_)

Nota: SHARE no tiene variables periodontales clinicas (NHANES OHXPER).
  dentist_12m es un proxy de conducta/acceso, no de enfermedad periodontal.
  Los codigos de missing SHARE son valores negativos (-1 a -16).

Uso:
  python src/share/share_pipeline.py
"""

import os, sys, warnings, joblib
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
RAW_DIR   = 'data/raw/share'
PROCESSED = 'data/processed'
EASY_DTA  = os.path.join(RAW_DIR, 'easySHARE_rel9-0-0_stata', 'easySHARE_rel9-0-0.dta')
W8_DIR    = os.path.join(RAW_DIR, 'sharew8_rel9-0-0_ALL_datasets_stata')

RANDOM_SEED = 42
TEST_SIZE   = 0.20

# ---------------------------------------------------------------------------
# Definicion de features (equivalentes ESdE)
# ---------------------------------------------------------------------------
COLS_NUMERIC = ['age', 'bmi', 'eurod', 'doctor_visits', 'alcohol_units']
COLS_ORDINAL = ['isced1997_r', 'sphus', 'co007_']
COLS_BINARY  = [
    # Sociodemografia / estilo de vida
    'female', 'smoking', 'ever_smoked', 'vigorous', 'moderate_act', 'alcohol',
    # Comorbilidades (equivalentes C5a_* de ESdE)
    'hta', 'colesterol_dx', 'infarto', 'enf_pulmonar', 'artritis', 'ictus', 'irc', 'afect_dx',
    # Medicacion (equivalentes K3_* de ESdE)
    'med_hta', 'med_colesterol',
    # Acceso sanitario (equivalentes L1, I14 de ESdE)
    'flu_vaccine', 'dentist_12m',
]
DENTAL_VAR  = 'dentist_12m'

SCENARIOS = {
    'share': {'drop_dental': False, 'label': 'SHARE Wave 8 CON dental (26 feat)'},
}


def _step(n, text):
    print(f'\n{"-"*60}\n  ETAPA {n}: {text}\n{"-"*60}')


def _clean(series, vmin=None, vmax=None):
    """Sustituye codigos de missing SHARE (valores < 0) por NaN."""
    s = series.copy().astype(float)
    s[s < 0] = np.nan
    if vmin is not None:
        s[s < vmin] = np.nan
    if vmax is not None:
        s[s > vmax] = np.nan
    return s


def _binary_1_5(series):
    """Recodifica variables SHARE con 1=si, 5=no -> 1/0."""
    return series.map({1.0: 1.0, 5.0: 0.0})


def _binary_0_1(series):
    """Limpia variables SHARE ya codificadas 0/1 (ph006d*, ph011d*)."""
    return _clean(series, vmin=0, vmax=1)


# ---------------------------------------------------------------------------
# ETAPA 1: Carga y fusion
# ---------------------------------------------------------------------------
def load_and_merge():
    _step(1, 'Carga y fusion de modulos SHARE Wave 8')

    # easySHARE Wave 8 (demograficas, estilo de vida, salud general)
    es = pd.read_stata(EASY_DTA, convert_categoricals=False)
    w8 = es[es['wave'] == 8][[
        'mergeid', 'female', 'age', 'isced1997_r', 'bmi',
        'smoking', 'ever_smoked', 'br015_', 'sphus', 'eurod',
        'co007_', 'hc002_mod',
    ]].copy()
    print(f'  easySHARE Wave 8: {len(w8):,} participantes')

    # PH: diabetes (target + medicacion DM) + comorbilidades + medicacion
    ph_cols = ['mergeid', 'ph006d5', 'ph011d6',
               'ph006d1', 'ph006d2', 'ph006d3', 'ph006d4', 'ph006d6',
               'ph006d18', 'ph006d20', 'ph006d21',
               'ph011d1', 'ph011d2']
    ph = pd.read_stata(
        os.path.join(W8_DIR, 'sharew8_rel9-0-0_ph.dta'),
        convert_categoricals=False)[ph_cols]

    # HC: dentista + vacuna gripe
    hc = pd.read_stata(
        os.path.join(W8_DIR, 'sharew8_rel9-0-0_hc.dta'),
        convert_categoricals=False)[['mergeid', 'hc010_', 'hc884_']]

    # BR: alcohol (binario + cantidad) + actividad moderada
    br = pd.read_stata(
        os.path.join(W8_DIR, 'sharew8_rel9-0-0_br.dta'),
        convert_categoricals=False)[['mergeid', 'br039_', 'br040_', 'br016_']]

    # Merge sobre mergeid
    df = w8.merge(ph, on='mergeid', how='left')
    df = df.merge(hc, on='mergeid', how='left')
    df = df.merge(br, on='mergeid', how='left')

    print(f'  Dataset fusionado: {len(df):,} filas, {len(df.columns)} cols')
    return df


# ---------------------------------------------------------------------------
# ETAPA 2: Limpieza y codificacion
# ---------------------------------------------------------------------------
def clean_and_encode(df):
    _step(2, 'Limpieza de codigos missing y codificacion')

    # --- Numericas ---
    df['age']         = _clean(df['age'],  vmin=50, vmax=110)
    df['bmi']         = _clean(df['bmi'],  vmin=12, vmax=80)
    df['eurod']       = _clean(df['eurod'], vmin=0, vmax=12)
    # Sueno: te050_ en horas enteras (1-14 h rango razonable)
    # sleep_hours (te050_) EXCLUIDA: missing estructural en 8 paises (100% sin dato),
    # 33.5% total — MNAR, imputacion por mediana introduciria sesgo geografico.

    # --- Ordinales ---
    df['isced1997_r']  = _clean(df['isced1997_r'], vmin=0, vmax=6)
    df['sphus']        = _clean(df['sphus'],  vmin=1, vmax=5)
    df['co007_']       = _clean(df['co007_'], vmin=1, vmax=4)
    # hc002_mod: visitas medico 0=nunca ... 8+=muchas
    # doctor_visits: visitas al medico en 12 meses, capada (winsorize) a 12.
    # _clean solo elimina negativos (missing SHARE); clip capa el extremo superior.
    df['doctor_visits'] = _clean(df['hc002_mod'], vmin=0).clip(upper=12)
    df.drop(columns=['hc002_mod'], inplace=True)

    # --- Binarias: sociodem / estilo de vida ---
    df['female']      = _clean(df['female'], vmin=0, vmax=1)
    df['smoking']     = _binary_1_5(df['smoking'])
    df['ever_smoked'] = _binary_1_5(df['ever_smoked'])
    df['vigorous']     = np.where(df['br015_'].isin([1.0, 2.0]), 1.0,
                         np.where(df['br015_'].isin([3.0, 4.0]), 0.0, np.nan))
    df['moderate_act'] = np.where(df['br016_'].isin([1.0, 2.0]), 1.0,
                         np.where(df['br016_'].isin([3.0, 4.0]), 0.0, np.nan))
    df.drop(columns=['br015_', 'br016_'], inplace=True)
    df['alcohol']       = _binary_1_5(df['br039_'])
    # alcohol_units: unidades/semana capadas a 50. No bebedores -> 0 (skip logic).
    df['alcohol_units'] = _clean(df['br040_'], vmin=0).clip(upper=50)
    df.loc[df['alcohol'] == 0, 'alcohol_units'] = 0.0
    df.drop(columns=['br039_', 'br040_'], inplace=True)

    # --- Binarias: comorbilidades (ph006d* -> ya 0/1) ---
    df['hta']           = _binary_0_1(df['ph006d2'])   # HTA
    df['colesterol_dx'] = _binary_0_1(df['ph006d3'])   # Colesterol alto diagnosticado
    df['infarto']       = _binary_0_1(df['ph006d1'])   # Infarto
    df['ictus']         = _binary_0_1(df['ph006d4'])   # Ictus
    df['enf_pulmonar']  = _binary_0_1(df['ph006d6'])   # Enf. pulmonar cronica (EPOC, asma cronica...)
    df['artritis']      = _binary_0_1(df['ph006d20'])  # Osteoartritis
    df['irc']           = _binary_0_1(df['ph006d21'])  # Enf. renal cronica
    df['afect_dx']      = _binary_0_1(df['ph006d18'])  # Trastorno afectivo/emocional (no solo depresion)
    df.drop(columns=['ph006d1','ph006d2','ph006d3','ph006d4','ph006d6',
                     'ph006d18','ph006d20','ph006d21'], inplace=True)

    # --- Binarias: medicacion (ph011d* -> ya 0/1) ---
    df['med_hta']         = _binary_0_1(df['ph011d2'])  # Medicacion HTA
    df['med_colesterol']  = _binary_0_1(df['ph011d1'])  # Medicacion colesterol
    df.drop(columns=['ph011d1', 'ph011d2'], inplace=True)

    # --- Binarias: acceso sanitario ---
    df['flu_vaccine']  = _binary_1_5(df['hc884_'])   # Vacuna gripe
    df['dentist_12m']  = _binary_1_5(df['hc010_'])   # Visita dentista
    df.drop(columns=['hc884_', 'hc010_'], inplace=True)

    print('  Codificacion aplicada.')
    return df


# ---------------------------------------------------------------------------
# ETAPA 3: Target
# ---------------------------------------------------------------------------
def build_target(df):
    _step(3, 'Variable objetivo: DIABETES (ph006d5=1 OR ph011d6=1)')
    # Positivo: diagnosticado (ph006d5=1) O toma medicacion antidiabetica (ph011d6=1)
    # Equivalente al criterio ESdE: C5a_12=1 OR K3_19a=1
    # Los 406 casos con ph006d5=0 pero ph011d6=1 se tratan como positivos.
    # Negativo: ph006d5=0 AND ph011d6 != 1

    dx  = df['ph006d5'].replace({v: np.nan for v in [-1,-2,-3,-7,-9]})
    med = df['ph011d6'].replace({v: np.nan for v in [-1,-2,-3,-7,-9]})

    positive = (dx == 1.0) | (med == 1.0)
    negative = (dx == 0.0) & (med != 1.0)

    df['DIABETES'] = np.nan
    df.loc[positive, 'DIABETES'] = 1.0
    df.loc[negative, 'DIABETES'] = 0.0
    df.drop(columns=['ph006d5', 'ph011d6'], inplace=True)

    n  = len(df)
    n1 = int((df['DIABETES'] == 1).sum())
    n0 = int((df['DIABETES'] == 0).sum())
    excl = n - n1 - n0
    print(f'  Positivos: {n1:,} ({n1/n*100:.1f}%)  '
          f'Negativos: {n0:,} ({n0/n*100:.1f}%)  '
          f'Excluidos: {excl:,}')
    return df


# ---------------------------------------------------------------------------
# ETAPA 4: Exclusiones
# ---------------------------------------------------------------------------
def exclude_records(df):
    _step(4, 'Exclusion de registros sin objetivo o covariables criticas ausentes')
    n0 = len(df)
    df = df[df['DIABETES'].notna()].copy()
    df = df[df['age'].notna()].copy()
    df = df[df['bmi'].notna()].copy()
    print(f'  {n0:,} -> {len(df):,}  (eliminados: {n0-len(df):,})')

    # Tasas de missing en variables del modelo
    model_vars = COLS_NUMERIC + COLS_ORDINAL + COLS_BINARY
    miss = df[model_vars].isnull().mean() * 100
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss):
        print('  Missing residual (sera imputado):')
        for v, pct in miss.items():
            print(f'    {v:<20} {pct:.1f}%')
    return df


# ---------------------------------------------------------------------------
# ETAPA 5: Split y preprocesamiento
# ---------------------------------------------------------------------------
def split_and_preprocess(df, output, drop_dental=False):
    _step(5, f'Split 80/20 + preprocesamiento  ->  {output}')

    X = df.drop(columns=['DIABETES', 'mergeid'], errors='ignore')
    y = df['DIABETES'].astype(int)

    if drop_dental and DENTAL_VAR in X.columns:
        X = X.drop(columns=[DENTAL_VAR])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)

    num = [c for c in COLS_NUMERIC if c in X_tr.columns]
    ord_c = [c for c in COLS_ORDINAL if c in X_tr.columns]
    bin_c = [c for c in COLS_BINARY  if c in X_tr.columns]

    prep = ColumnTransformer([
        ('num',    Pipeline([('i', SimpleImputer(strategy='median')),
                             ('s', StandardScaler())]),   num),
        ('ord',    Pipeline([('i', SimpleImputer(strategy='most_frequent')),
                             ('e', OrdinalEncoder(
                                 handle_unknown='use_encoded_value',
                                 unknown_value=-1))]),    ord_c),
        ('binary', Pipeline([('i', SimpleImputer(strategy='most_frequent'))]), bin_c),
    ], remainder='drop', verbose_feature_names_out=False)

    X_tr_p = pd.DataFrame(prep.fit_transform(X_tr), columns=prep.get_feature_names_out())
    X_te_p = pd.DataFrame(prep.transform(X_te),     columns=prep.get_feature_names_out())

    print(f'  Train: {X_tr_p.shape}  |  Test: {X_te_p.shape}')
    print(f'  Positivos train: {y_tr.mean()*100:.1f}%  '
          f'|  Missings: {X_tr_p.isnull().sum().sum()}')

    os.makedirs(output, exist_ok=True)
    os.makedirs(os.path.join(output, 'plots'),  exist_ok=True)
    os.makedirs(os.path.join(output, 'models'), exist_ok=True)

    X_tr_p.to_parquet(os.path.join(output, 'X_train.parquet'), index=False)
    X_te_p.to_parquet(os.path.join(output, 'X_test.parquet'),  index=False)
    y_tr.to_frame().to_parquet(os.path.join(output, 'y_train.parquet'), index=False)
    y_te.to_frame().to_parquet(os.path.join(output, 'y_test.parquet'),  index=False)
    joblib.dump(prep, os.path.join(output, 'preprocessor.pkl'))
    print(f'  Guardado en: {output}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print('\n' + '='*62)
    print('  SHARE Wave 8 (2019-20) - PIPELINE')
    print('='*62)

    df = load_and_merge()
    df = clean_and_encode(df)
    df = build_target(df)
    df = exclude_records(df)

    for name, cfg in SCENARIOS.items():
        split_and_preprocess(
            df.copy(),
            os.path.join(PROCESSED, name),
            drop_dental=cfg['drop_dental'])

    print('\n' + '='*62)
    print('  PIPELINE SHARE COMPLETADO')
    print('  Ejecuta share_incremental_modelos.py para entrenar los modelos.')
    print('='*62)


if __name__ == '__main__':
    main()
