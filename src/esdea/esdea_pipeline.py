"""
esdea_pipeline.py
==================
Pipeline de preprocesamiento para la Encuesta de Salud de Espana (ESdE) 2023
cuestionario de adultos.

Variable objetivo: DIABETES_RISK
  Positivo: C5a_12='1' (diagnostico medico de diabetes)
         OR K3_19a='1' (consume medicacion para diabetes)
  Negativo: C5a_12='2' (no diagnosticada) Y K3_19a!='1'
  Excluidos: ambas NC/missing

Predictores (equivalentes BRFSS + variables periodontales propias ESdE):
  Sociodemograficos : EDADa, SEXOa, NIVEST, CLASE_PR
  Antropometricos   : N1, N2 -> BMI continuo
  Estilo de vida    : O2, Q1, R1, CMD1, R3
  Salud general     : C1, CUADROS_DEPRESIVOS
  Enfermedades      : C5a_1, C5a_2, C5a_6, C5a_10, C5a_15, C5a_21, C5a_24, C5a_30
  Acceso/medicacion : I1, K3_12a, K3_18a, M3_1, M3_2, L1, L6
  Salud oral        : C4, I14, I17_2, I17_4, I17_5, I17_7

Notas vs BRFSS:
  - No hay equivalente a PHYSHLTH/MENTHLTH ni SLEPTIM1 en ESdE 2023
  - No hay prediabetes autorreferida (solo DM diagnosticada)
  - I17_4 (encias sangran) e I17_5 (dientes moviles) son indicadores periodontales clave

Salidas: data/processed/esdea/
"""

import os, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer

warnings.filterwarnings('ignore')

XPT_PATH   = r'data/raw/encuesta_nacional_salud/datos_2023/ESdEadulto_2023/SAS/esdeadulto_2023.sas7bdat'
OUTPUT_DIR  = 'data/processed/esdea'
PLOTS_DIR   = os.path.join(OUTPUT_DIR, 'plots')
RANDOM_SEED = 42
TEST_SIZE   = 0.20

SOCIODEM    = ['EDADa', 'SEXOa', 'NIVEST', 'CLASE_PR']
ANTROPOM    = ['N1', 'N2']
ESTILO_VIDA = ['O2', 'Q1', 'R1', 'CMD1', 'R3']
SALUD       = ['C1', 'CUADROS_DEPRESIVOS',
               'C5a_1', 'C5a_2', 'C5a_6', 'C5a_10',
               'C5a_15', 'C5a_21', 'C5a_24', 'C5a_30']
ACCESO      = ['I1', 'K3_12a', 'K3_18a', 'M3_1', 'M3_2', 'L1', 'L6']
ORAL        = ['C4', 'I14', 'I17_2', 'I17_4', 'I17_5', 'I17_7']
OBJETIVO    = ['C5a_12', 'K3_19a']

ALL_VARS = SOCIODEM + ANTROPOM + ESTILO_VIDA + SALUD + ACCESO + ORAL + OBJETIVO

# 9/99/999 = No contesta / No consta
MISSING_CODES = {
    'EDADa':            [],
    'SEXOa':            [],
    'NIVEST':           ['99'],
    'CLASE_PR':         ['9'],
    'N1':               [999],
    'N2':               [999],
    'O2':               ['9'],
    'Q1':               ['9'],
    'R1':               ['99'],
    'CMD1':             [999],
    'R3':               ['99'],
    'C1':               ['9'],
    'CUADROS_DEPRESIVOS': ['9'],
    'C5a_1':            ['9'],
    'C5a_2':            ['9'],
    'C5a_6':            ['9'],
    'C5a_10':           ['9'],
    'C5a_15':           ['9'],
    'C5a_21':           ['9'],
    'C5a_24':           ['9'],
    'C5a_30':           ['9'],
    'I1':               ['9'],
    'K3_12a':           ['9'],
    'K3_18a':           ['9'],
    'M3_1':             ['9'],
    'M3_2':             ['9'],
    'L1':               ['9'],
    'L6':               ['9'],
    'C4':               ['9'],
    'I14':              ['9'],
    'I17_2':            ['9'],
    'I17_4':            ['9'],
    'I17_5':            ['9'],
    'I17_7':            ['9'],
    'C5a_12':           ['9'],
    'K3_19a':           ['9'],
}

COLS_NUMERIC = ['EDADa', 'BMI', 'CMD1']
COLS_ORDINAL = ['NIVEST', 'CLASE_PR', 'C1', 'O2', 'R1', 'R3', 'I1', 'I14', 'C4']
COLS_OHE     = ['Q1']
COLS_BINARY  = ['SEXOa', 'CUADROS_DEPRESIVOS',
                'C5a_1', 'C5a_2', 'C5a_6', 'C5a_10',
                'C5a_15', 'C5a_21', 'C5a_24', 'C5a_30',
                'K3_12a', 'K3_18a', 'M3_1', 'M3_2', 'L1', 'L6',
                'I17_2', 'I17_4', 'I17_5', 'I17_7']


def step(n, text):
    print(f'\n{"-"*60}\n  ETAPA {n}: {text}\n{"-"*60}')


def load_data(path):
    step(1, 'Carga y seleccion de variables')
    df = pd.read_sas(path, format='sas7bdat', encoding='latin-1')
    print(f'  Registros: {len(df):,}  |  Variables totales: {len(df.columns)}')
    vars_ok  = [v for v in ALL_VARS if v in df.columns]
    missing  = [v for v in ALL_VARS if v not in df.columns]
    if missing:
        print(f'  AVISO - no encontradas: {missing}')
    df = df[vars_ok].copy()
    print(f'  Variables cargadas: {len(vars_ok)}/{len(ALL_VARS)}')
    return df


def replace_missing_codes(df):
    step(2, 'Sustitucion de codigos de missing')
    miss_before = df.isnull().mean() * 100

    # En K3, el NaN original del SAS suele proceder de un salto logico
    # (no entra al listado de medicacion). El codigo 9, en cambio, es
    # no respuesta y no debe transformarse despues en "no toma".
    for var in ['K3_12a', 'K3_18a', 'K3_19a']:
        if var in df.columns:
            df[f'__{var}_SKIP__'] = df[var].isna()

    for var, codes in MISSING_CODES.items():
        if var in df.columns and codes:
            df[var] = df[var].replace(codes, np.nan)
    miss_after = df.isnull().mean() * 100
    changed = (miss_after - miss_before)
    changed = changed[changed > 0.05].sort_values(ascending=False)
    print(f'  Variables con nuevos missings: {len(changed)}')
    for var, inc in changed.items():
        print(f'    {var:<20} {miss_before[var]:.1f}% -> {miss_after[var]:.1f}%')
    return df


def initial_adjustments(df):
    step(3, 'Ajustes iniciales')

    # BMI continuo desde talla (N1 cm) y peso (N2 kg)
    if 'N1' in df.columns and 'N2' in df.columns:
        talla_m = df['N1'] / 100
        df['BMI'] = df['N2'] / (talla_m ** 2)
        df['BMI'] = df['BMI'].where((df['BMI'] > 10) & (df['BMI'] < 80))
        df.drop(columns=['N1', 'N2'], inplace=True)
        print(f'  BMI derivado: media={df["BMI"].mean():.1f}, missing={df["BMI"].isna().mean()*100:.1f}%')

    # SEXOa: 1=Hombre, 2=Mujer -> 1/0
    if 'SEXOa' in df.columns:
        df['SEXOa'] = df['SEXOa'].map({'1': 1, '2': 0, 1: 1, 2: 0})

    # Enfermedades (alguna vez padecidas): 1=Si, 2=No -> 1/0
    for var in ['C5a_1', 'C5a_2', 'C5a_6', 'C5a_10',
                'C5a_15', 'C5a_21', 'C5a_24', 'C5a_30']:
        if var in df.columns:
            df[var] = df[var].map({'1': 1, '2': 0})

    # Indicadores orales: 1=Si, 2=No -> 1/0
    for var in ['I17_2', 'I17_4', 'I17_5', 'I17_7']:
        if var in df.columns:
            df[var] = df[var].map({'1': 1, '2': 0})

    # Si no se entra al listado K3, la ausencia significa que no se toma
    # ese medicamento. En el SAS llega como NaN por la logica de salto.
    for var in ['K3_12a', 'K3_18a']:
        if var in df.columns:
            skip_col = f'__{var}_SKIP__'
            if skip_col in df.columns:
                df.loc[df[skip_col] & df[var].isna(), var] = '2'
                df.drop(columns=[skip_col], inplace=True)
            else:
                df[var] = df[var].fillna('2')

    # Medicacion y practicas preventivas: 1=Si, 2=No -> 1/0
    for var in ['K3_12a', 'K3_18a', 'L1', 'L6']:
        if var in df.columns:
            df[var] = df[var].map({'1': 1, '2': 0})

    # Necesidad no cubierta por motivos economicos: 1=Si, 2=No,
    # 3=No lo ha necesitado. Solo 1 representa una barrera de acceso.
    for var in ['M3_1', 'M3_2']:
        if var in df.columns:
            df[var] = df[var].map({'1': 1, '2': 0, '3': 0})

    # CUADROS_DEPRESIVOS: 1=Mayor, 2=Otros -> 1 (depresion); 3=Sin -> 0
    if 'CUADROS_DEPRESIVOS' in df.columns:
        df['CUADROS_DEPRESIVOS'] = df['CUADROS_DEPRESIVOS'].map(
            {'1': 1, '2': 1, '3': 0})

    print('  Ajustes aplicados.')
    return df


def build_target(df):
    step(4, 'Construccion de la variable objetivo DIABETES_RISK')

    # Mismo criterio de salto logico para medicacion antidiabetica:
    # NaN original de K3_19a = no entra al listado de medicacion -> no toma.
    # Codigo 9 convertido a NaN = no respuesta -> objetivo no clasificable
    # si no hay diagnostico positivo.
    if 'K3_19a' in df.columns and '__K3_19a_SKIP__' in df.columns:
        df.loc[df['__K3_19a_SKIP__'] & df['K3_19a'].isna(), 'K3_19a'] = '2'
        df.drop(columns=['__K3_19a_SKIP__'], inplace=True)

    # Positivo: ha padecido diabetes alguna vez O toma medicacion para DM
    positive = (df['C5a_12'] == '1') | (df['K3_19a'] == '1')

    # Negativo: nunca ha padecido diabetes Y no toma medicacion DM
    negative = (df['C5a_12'] == '2') & (df['K3_19a'] == '2')

    df['DIABETES_RISK'] = np.nan
    df.loc[positive, 'DIABETES_RISK'] = 1
    df.loc[negative, 'DIABETES_RISK'] = 0
    df.drop(columns=['C5a_12', 'K3_19a'], inplace=True)

    n_pos = (df['DIABETES_RISK'] == 1).sum()
    n_neg = (df['DIABETES_RISK'] == 0).sum()
    n_tot = len(df)
    print(f'  Positivos: {n_pos:,} ({n_pos/n_tot*100:.1f}%)  '
          f'Negativos: {n_neg:,} ({n_neg/n_tot*100:.1f}%)')
    return df


def exclude_records(df):
    step(5, 'Exclusion de registros sin objetivo')
    n_before = len(df)
    df = df[df['DIABETES_RISK'].notna()].copy()
    print(f'  {n_before:,} -> {len(df):,}  (eliminados: {n_before-len(df):,})')
    return df


def split_and_preprocess(df):
    step(6, 'Split train/test (80/20) + preprocesamiento sklearn')
    X = df.drop(columns=['DIABETES_RISK'])
    y = df['DIABETES_RISK'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)

    num_cols = [c for c in COLS_NUMERIC if c in X_train.columns]
    ord_cols = [c for c in COLS_ORDINAL if c in X_train.columns]
    ohe_cols = [c for c in COLS_OHE     if c in X_train.columns]
    bin_cols = [c for c in COLS_BINARY  if c in X_train.columns]

    print(f'  Numericas: {num_cols}')
    print(f'  Ordinales: {ord_cols}')
    print(f'  OHE:       {ohe_cols}')
    print(f'  Binarias:  {bin_cols}')

    preprocessor = ColumnTransformer([
        ('num',    Pipeline([('i', SimpleImputer(strategy='median')),
                             ('s', StandardScaler())]),           num_cols),
        ('ord',    Pipeline([('i', SimpleImputer(strategy='most_frequent')),
                             ('e', OrdinalEncoder(handle_unknown='use_encoded_value',
                                                  unknown_value=-1))]), ord_cols),
        ('ohe',    Pipeline([('i', SimpleImputer(strategy='most_frequent')),
                             ('e', OneHotEncoder(drop='first', sparse_output=False,
                                                 handle_unknown='ignore'))]), ohe_cols),
        ('binary', Pipeline([('i', SimpleImputer(strategy='most_frequent'))]), bin_cols),
    ], remainder='drop', verbose_feature_names_out=False)

    X_train_p  = preprocessor.fit_transform(X_train)
    X_test_p   = preprocessor.transform(X_test)
    feat_names = preprocessor.get_feature_names_out()
    X_train_df = pd.DataFrame(X_train_p, columns=feat_names)
    X_test_df  = pd.DataFrame(X_test_p,  columns=feat_names)

    print(f'  Train: {X_train_df.shape}  |  Test: {X_test_df.shape}')
    print(f'  Positivos train: {y_train.mean()*100:.1f}%')
    print(f'  Missings residuales: {X_train_df.isnull().sum().sum()}')
    return X_train_df, X_test_df, y_train, y_test, preprocessor


def save_artifacts(X_train_df, X_test_df, y_train, y_test, preprocessor):
    step(7, 'Guardado de artefactos')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR,  exist_ok=True)
    X_train_df.to_parquet(os.path.join(OUTPUT_DIR, 'X_train.parquet'), index=False)
    X_test_df.to_parquet(os.path.join(OUTPUT_DIR,  'X_test.parquet'),  index=False)
    y_train.to_frame().to_parquet(os.path.join(OUTPUT_DIR, 'y_train.parquet'), index=False)
    y_test.to_frame().to_parquet(os.path.join(OUTPUT_DIR,  'y_test.parquet'),  index=False)
    joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, 'preprocessor.pkl'))
    print(f'  Guardado en: {OUTPUT_DIR}')
    print(f'  Features totales: {X_train_df.shape[1]}')
    print(f'  Features: {list(X_train_df.columns)}')


def main():
    print('\n' + '='*60)
    print('  ESdE 2023 ADULTOS - PIPELINE DE PREPROCESAMIENTO')
    print('='*60)
    df = load_data(XPT_PATH)
    df = replace_missing_codes(df)
    df = initial_adjustments(df)
    df = build_target(df)
    df = exclude_records(df)
    X_tr, X_te, y_tr, y_te, prep = split_and_preprocess(df)
    save_artifacts(X_tr, X_te, y_tr, y_te, prep)
    print('\n' + '='*60)
    print('  PREPROCESAMIENTO ESdE 2023 COMPLETADO')
    print('='*60 + '\n')


if __name__ == '__main__':
    main()
