"""
brfss_2023_enhanced_pipeline.py
================================
Pipeline de preprocesamiento BRFSS 2023 con variables ampliadas.

Mantiene todas las variables del pipeline base 2023 y añade:
  _RFDRHV8  - Bebedor empedernido derivado CDC (binaria)
  _TOTINDA  - Realizo actividad fisica (binaria)
  CHECKUP1  - Ultima revision rutinaria (ordinal)
  MEDCOST1  - No pudo ver medico por coste (binaria)
  PERSDOC3  - Tiene medico de cabecera (binaria)
  AVEDRNK3  - Bebidas alcoholicas promedio/dia (num)
  CHOLMED3  - Toma medicacion para colesterol (binaria)
  [LMTJOIN3 excluida: 94.7% missing en 2023, modulo opcional muy reducido]

Salidas: data/processed/brfss/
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

XPT_PATH    = r'C:\Users\bende\Documents\BAUL\ESTUDIAR\UNIR\TFM\DATOS\BRFSS\LLCP2023.XPT_'
OUTPUT_DIR  = 'data/processed/brfss'
PLOTS_DIR   = os.path.join(OUTPUT_DIR, 'plots')
RANDOM_SEED = 42
TEST_SIZE   = 0.20

# Variables base 2023
SOCIODEM    = ['_AGE80', 'SEXVAR', 'EDUCA', 'EMPLOY1', 'INCOME3']
ANTROPOM    = ['_BMI5']
ESTILO_VIDA = ['EXERANY2', '_SMOKER3', 'DRNKANY6']
SALUD       = ['GENHLTH', 'ADDEPEV3', 'CVDINFR4', 'CHCKDNY2',
               'PHYSHLTH', 'MENTHLTH', 'HAVARTH4', 'ASTHMA3']
CARDIOVASC  = ['BPHIGH6', 'TOLDHI3', 'CHOLCHK3', '_PACAT3', '_PASTRNG']
# Variables nuevas
NUEVAS      = ['_RFDRHV8', '_TOTINDA',
               'CHECKUP1', 'MEDCOST1', 'PERSDOC3', 'AVEDRNK3',
               'CHOLMED3']  # LMTJOIN3 excluida (94.7% missing)
OBJETIVO    = ['DIABETE4', 'PREDIAB2']

ALL_VARS = SOCIODEM + ANTROPOM + ESTILO_VIDA + SALUD + CARDIOVASC + NUEVAS + OBJETIVO

MISSING_CODES = {
    '_AGE80':   [],            'SEXVAR':   [7, 9],
    'EDUCA':    [9],           'EMPLOY1':  [9],
    'INCOME3':  [77, 99],      '_BMI5':    [],
    'EXERANY2': [7, 9],        '_SMOKER3': [9],
    'DRNKANY6': [7, 9],
    'GENHLTH':  [7, 9],        'ADDEPEV3': [7, 9],
    'CVDINFR4': [7, 9],        'CHCKDNY2': [7, 9],
    'PHYSHLTH': [77, 99],      'MENTHLTH': [77, 99],
    'HAVARTH4': [7, 9],        'ASTHMA3':  [7, 9],
    'BPHIGH6':  [2, 7, 9],
    'TOLDHI3':  [7, 9],        'CHOLCHK3': [6, 7, 8, 9],
    '_PACAT3':  [9],           '_PASTRNG': [9],
    '_RFDRHV8': [9],           '_TOTINDA': [9],
    'CHECKUP1': [7, 9],
    'MEDCOST1': [7, 9],        'PERSDOC3': [7, 9],
    'AVEDRNK3': [77, 99],
    'CHOLMED3': [7, 9],
    'DIABETE4': [7, 9],        'PREDIAB2': [7, 9],
}

COLS_NUMERIC = ['_AGE80', 'BMI', 'PHYSHLTH', 'MENTHLTH', 'AVEDRNK3']
COLS_ORDINAL = ['EDUCA', 'INCOME3', 'GENHLTH', 'CHOLCHK3', '_PACAT3',
                'CHECKUP1']
COLS_OHE     = ['EMPLOY1', '_SMOKER3']
COLS_BINARY  = ['SEXVAR', 'EXERANY2', 'DRNKANY6', 'ADDEPEV3', 'CVDINFR4',
                'CHCKDNY2', 'HAVARTH4', 'ASTHMA3', 'BPHIGH6', 'TOLDHI3',
                '_PASTRNG', '_RFDRHV8', '_TOTINDA',
                'MEDCOST1', 'PERSDOC3', 'CHOLMED3']


def step(n, text):
    print(f'\n{"-"*60}\n  ETAPA {n}: {text}\n{"-"*60}')


def load_data(path):
    step(1, 'Carga y seleccion de variables')
    df = pd.read_sas(path, format='xport', encoding='latin-1')
    df.columns = df.columns.str.upper()
    print(f'  Registros: {len(df):,}  |  Variables totales: {len(df.columns)}')
    vars_ok = [v for v in ALL_VARS if v in df.columns]
    missing = [v for v in ALL_VARS if v not in df.columns]
    if missing:
        print(f'  AVISO - no encontradas: {missing}')
    df = df[vars_ok].copy()
    print(f'  Variables cargadas: {len(vars_ok)}/{len(ALL_VARS)}')
    return df


def replace_missing_codes(df):
    step(2, 'Sustitucion de codigos de missing')
    for var in ['PHYSHLTH', 'MENTHLTH', 'AVEDRNK3']:
        if var in df.columns:
            df[var] = df[var].replace(88, 0)
    miss_before = df.isnull().mean() * 100
    for var, codes in MISSING_CODES.items():
        if var in df.columns and codes:
            df[var] = df[var].replace(codes, np.nan)
    miss_after = df.isnull().mean() * 100
    changed = (miss_after - miss_before)
    changed = changed[changed > 0].sort_values(ascending=False)
    print(f'  Variables con nuevos missings: {len(changed)}')
    for var, inc in changed.items():
        print(f'    {var:<15} {miss_before[var]:.1f}% -> {miss_after[var]:.1f}%')
    return df


def initial_adjustments(df):
    step(3, 'Ajustes iniciales')
    if '_BMI5' in df.columns:
        df['BMI'] = df['_BMI5'] / 100
        df.drop(columns=['_BMI5'], inplace=True)

    for var in ['SEXVAR', 'EXERANY2', 'DRNKANY6', 'ADDEPEV3', 'CVDINFR4',
                'CHCKDNY2', 'HAVARTH4', 'ASTHMA3', 'TOLDHI3', '_PASTRNG',
                'CHOLMED3']:  # LMTJOIN3 excluida (94.7% missing)
        if var in df.columns:
            df[var] = df[var].map({1: 1, 2: 0})

    if 'BPHIGH6' in df.columns:
        df['BPHIGH6'] = df['BPHIGH6'].map({1: 1, 4: 1, 3: 0})

    if 'GENHLTH' in df.columns:
        df['GENHLTH'] = df['GENHLTH'].map({1: 4, 2: 3, 3: 2, 4: 1, 5: 0})

    if '_RFDRHV8' in df.columns:
        df['_RFDRHV8'] = df['_RFDRHV8'].map({1: 0, 2: 1})

    if '_TOTINDA' in df.columns:
        df['_TOTINDA'] = df['_TOTINDA'].map({1: 1, 2: 0})

    if 'MEDCOST1' in df.columns:
        df['MEDCOST1'] = df['MEDCOST1'].map({1: 1, 2: 0})

    if 'PERSDOC3' in df.columns:
        df['PERSDOC3'] = df['PERSDOC3'].map({1: 1, 2: 1, 3: 0})

    if 'CHECKUP1' in df.columns:
        df['CHECKUP1'] = df['CHECKUP1'].replace(8, 5)

    print('  Ajustes aplicados.')
    return df


def build_target(df):
    step(4, 'Construccion de la variable objetivo')
    positive = (df['DIABETE4'] == 1)
    negative = (df['DIABETE4'] == 3)
    df['DIABETES_RISK'] = np.nan
    df.loc[positive, 'DIABETES_RISK'] = 1
    df.loc[negative, 'DIABETES_RISK'] = 0
    df.drop(columns=['DIABETE4', 'PREDIAB2'], inplace=True)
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

    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p  = preprocessor.transform(X_test)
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
    os.makedirs(PLOTS_DIR, exist_ok=True)
    X_train_df.to_parquet(os.path.join(OUTPUT_DIR, 'X_train.parquet'), index=False)
    X_test_df.to_parquet(os.path.join(OUTPUT_DIR,  'X_test.parquet'),  index=False)
    y_train.to_frame().to_parquet(os.path.join(OUTPUT_DIR, 'y_train.parquet'), index=False)
    y_test.to_frame().to_parquet(os.path.join(OUTPUT_DIR,  'y_test.parquet'),  index=False)
    joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, 'preprocessor.pkl'))
    print(f'  Guardado en: {OUTPUT_DIR}')
    print(f'  Features totales: {X_train_df.shape[1]}')


def main():
    print('\n' + '='*60)
    print('  BRFSS 2023 ENHANCED - PIPELINE DE PREPROCESAMIENTO')
    print('='*60)
    df = load_data(XPT_PATH)
    df = replace_missing_codes(df)
    df = initial_adjustments(df)
    df = build_target(df)
    df = exclude_records(df)
    X_tr, X_te, y_tr, y_te, prep = split_and_preprocess(df)
    save_artifacts(X_tr, X_te, y_tr, y_te, prep)
    print('\n' + '='*60)
    print('  PREPROCESAMIENTO 2023 ENHANCED COMPLETADO')
    print('='*60 + '\n')


if __name__ == '__main__':
    main()
