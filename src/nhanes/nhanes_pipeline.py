"""
nhanes_pipeline.py
==================
Pipeline NHANES 2009-2014 (ciclos F+G+H).
Solo participantes con examen periodontal completo (OHDPDSTS=1).

Nuevas variables respecto a la version base:
  BPQ020  - Hipertension diagnosticada
  BPQ080  - Colesterol alto diagnosticado
  BPQ100D - Medicacion colesterol
  BPQ050A - Medicacion hipertension
  MCQ010  - Asma diagnosticada
  MCQ160E - Infarto de miocardio
  MCQ160A - Artritis diagnosticada
  MCQ160L - Enfermedad renal
  SLD010H - Horas de sueno
  HUQ010  - Salud general autopercibida

Variable objetivo: DIABETES_RISK
  Positivo: DIQ010=1 O LBXGH>=6.5
  Negativo: DIQ010=2 AND (LBXGH<6.5 o sin lab)

Salidas: data/processed/nhanes/
"""

import os, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer

warnings.filterwarnings('ignore')

RAW_DIR     = 'data/raw/nhanes'
OUTPUT_DIR  = 'data/processed/nhanes'
PLOTS_DIR   = os.path.join(OUTPUT_DIR, 'plots')
RANDOM_SEED = 42
TEST_SIZE   = 0.20
MIN_AGE     = 20
CYCLES      = ['F', 'G', 'H']

TEETH    = ['02','03','04','05','06','07','08','09','10','11','12','13','14','15',
            '18','19','20','21','22','23','24','25','26','27','28','29','30','31']

# Todos los sitios por diente: D=distofacial M=midfacial S=mesiofacial
#                               P=distopalatal/lingual L=midlingual A=mesopalatal/lingual
PC_SITES = ['PCD', 'PCM', 'PCS', 'PCP', 'PCL', 'PCA']   # pocket depth (6 sitios)
LA_SITES = ['LAD', 'LAM', 'LAS', 'LAP', 'LAL', 'LAA']   # attachment loss (6 sitios)

# Sitios INTERPROXIMALES (Eke et al. 2012, J Periodontol 83:1449-54):
# D=distofacial  S=mesiofacial  P=distopalatal  A=mesopalatal/lingual
# Excluidos M (midfacial) y L (midlingual) que no son interproximales.
PC_INTERPROX = ['PCD', 'PCS', 'PCP', 'PCA']
LA_INTERPROX = ['LAD', 'LAS', 'LAP', 'LAA']

ALL_PC_COLS = [f'OHX{t}{s}' for t in TEETH for s in PC_SITES]
ALL_LA_COLS = [f'OHX{t}{s}' for t in TEETH for s in LA_SITES]
ALL_PERIO_COLS = ALL_PC_COLS + ALL_LA_COLS

COLS_NUMERIC = ['RIDAGEYR', 'INDFMPIR', 'BMXBMI', 'BMXWAIST',
                'ALQ130', 'PAD680', 'SLD010H',
                'PERIO_PD_MEAN', 'PERIO_PD_MAX',
                'PERIO_LA_MEAN', 'PERIO_LA_MAX']
COLS_ORDINAL = ['DMDEDUC2', 'SMK_STATUS', 'HUQ010']
COLS_BINARY  = ['RIAGENDR', 'ALQ101', 'PAQ650', 'PAQ665',
                'BPQ020', 'BPQ080', 'BPQ100D', 'BPQ050A',
                'MCQ010', 'MCQ160E', 'MCQ160A', 'MCQ160L',
                'MCQ300C',
                'WHQ030_SP', 'WHQ030_BP',
                'PERIO_MODERATE', 'PERIO_SEVERE']


def step(n, text):
    print(f'\n{"-"*60}\n  ETAPA {n}: {text}\n{"-"*60}')


def read_module(module, suffix, cols=None):
    path = os.path.join(RAW_DIR, f'{module}_{suffix}.xpt')
    if not os.path.exists(path):
        return None
    df = pd.read_sas(path, format='xport', encoding='latin-1')
    df.columns = df.columns.str.upper()
    if cols:
        available = [c for c in cols if c in df.columns]
        df = df[available]
    return df


def load_cycles(module, cols=None):
    frames = [read_module(module, s, cols) for s in CYCLES]
    frames = [f for f in frames if f is not None]
    if not frames:
        raise FileNotFoundError(f'No se encontro modulo {module}')
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
def load_and_merge():
    step(1, 'Carga y fusion de modulos NHANES (ciclos F+G+H)')

    # OHXPER: filtrar a examen completo ANTES del join
    ohx_frames = []
    for suffix in CYCLES:
        ohx = read_module('OHXPER', suffix,
                          ['SEQN','OHDPDSTS'] + ALL_PERIO_COLS)
        if ohx is not None:
            ohx_ok = ohx[ohx['OHDPDSTS'] == 1].copy()
            ohx_frames.append(ohx_ok)
            print(f'  OHXPER_{suffix}: {len(ohx_ok):,} examen completo '
                  f'(de {len(ohx):,})')
    ohx_all = pd.concat(ohx_frames, ignore_index=True)

    # DEMO -> adultos con examen MEC
    demo = load_cycles('DEMO', ['SEQN','RIDSTATR','RIDAGEYR','RIAGENDR',
                                'DMDEDUC2','INDFMPIR','WTMEC2YR'])
    demo = demo[(demo['RIDSTATR'] == 2) & (demo['RIDAGEYR'] >= MIN_AGE)].copy()
    demo.drop(columns=['RIDSTATR'], inplace=True)

    # Base: INNER join DEMO x OHXPER
    df = demo.merge(ohx_all, on='SEQN', how='inner')
    print(f'  Base (adultos + perio completo): {len(df):,}')

    # Left join del resto
    modulos = [
        ('BMX',   ['SEQN','BMXBMI','BMXWAIST']),
        ('BPX',   ['SEQN','BPXSY1']),
        ('TCHOL', ['SEQN','LBXTC']),
        ('SMQ',   ['SEQN','SMQ020','SMQ040']),
        ('PAQ',   ['SEQN','PAQ650','PAQ665','PAD680']),
        ('ALQ',   ['SEQN','ALQ101','ALQ130']),
        ('DIQ',   ['SEQN','DIQ010']),
        ('GHB',   ['SEQN','LBXGH']),
        ('GLU',   ['SEQN','LBXGLU']),
        ('BPQ',   ['SEQN','BPQ020','BPQ080','BPQ100D','BPQ050A']),
        ('MCQ',   ['SEQN','MCQ010','MCQ160E','MCQ160A','MCQ160L','MCQ300C']),
        ('SLQ',   ['SEQN','SLD010H']),
        ('HUQ',   ['SEQN','HUQ010']),
        ('WHQ',   ['SEQN','WHQ030']),
    ]
    for module, cols in modulos:
        try:
            mod_df = load_cycles(module, cols)
            df = df.merge(mod_df, on='SEQN', how='left')
        except FileNotFoundError:
            print(f'  AVISO: modulo {module} no encontrado, se omite')

    print(f'  Dataset inicial: {len(df):,} filas, {len(df.columns)} cols')
    return df


# ---------------------------------------------------------------------------
def replace_missing_codes(df):
    step(2, 'Sustitucion de codigos de missing')

    # pd.read_sas convierte los sitios no examinados (diente ausente) a NaN.
    # Los sitios sondados con LA=0 (insercion al nivel del CEJ) llegan como
    # 5.397605e-79 en lugar de 0.0: quirk de la conversion IBM float -> IEEE 754
    # en estos XPT concretos (confirmado: cuando LAD=5.4e-79, PCD tiene 1-4mm validos).
    # Por tanto: notna() & <1  ->  0 (medicion real LA=0 o PD=0).
    for col in ALL_PERIO_COLS:
        if col in df.columns:
            df[col] = df[col].replace(99, np.nan)
            df[col] = df[col].mask(df[col].notna() & (df[col] < 1), 0)

    miss_map = {
        'DMDEDUC2': [7, 9],
        'SMQ020':   [7, 9], 'SMQ040':  [7, 9],
        'PAQ650':   [7, 9], 'PAQ665':  [7, 9],
        'PAD680':   [7777, 9999],
        'ALQ101':   [7, 9], 'ALQ130':  [777, 999],
        'DIQ010':   [7, 9],
        'BPXSY1':   [0],
        'BPQ020':   [7, 9], 'BPQ080':  [7, 9],
        'MCQ010':   [7, 9], 'MCQ160E': [7, 9],
        'MCQ160A':  [7, 9], 'MCQ160L': [7, 9],
        'MCQ300C':  [7, 9],
        'HUQ010':   [7, 9],
        'WHQ030':   [7, 9],
        'SLD010H':  [77, 99],
    }
    for var, codes in miss_map.items():
        if var in df.columns:
            df[var] = df[var].replace(codes, np.nan)

    return df


# ---------------------------------------------------------------------------
def derive_periodontal_features(df):
    step(3, 'Derivacion de variables periodontales (CDC/AAP)')

    # OHDPDSTS=1 identifica examen periodontal completo, pero en los XPT hay
    # participantes sin ningun sitio periodontal utilizable tras convertir
    # 99="Cannot be assessed" a NaN. No deben clasificarse como no periodontitis.
    perio_cols = [c for c in ALL_PERIO_COLS if c in df.columns]
    usable_sites = df[perio_cols].notna().sum(axis=1)
    n_before = len(df)
    df = df[usable_sites > 0].copy()
    n_excluded = n_before - len(df)
    if n_excluded:
        print(f'  Excluidos sin sitios periodontales utilizables: {n_excluded:,}')

    # Máximo por diente usando TODOS los sitios (6): para features continuas
    # Máximo por diente usando solo INTERPROXIMALES (4): para clasificación CDC/AAP
    # (Eke et al. 2012: "≥2 interproximal sites with CAL ≥Xmm, not on same tooth")
    pc_per_tooth   = pd.DataFrame(index=df.index)  # 6 sitios → features continuas
    la_per_tooth   = pd.DataFrame(index=df.index)
    pc_interprox   = pd.DataFrame(index=df.index)  # 4 sitios → clasificación CDC/AAP
    la_interprox   = pd.DataFrame(index=df.index)

    for t in TEETH:
        pc_all = [f'OHX{t}{s}' for s in PC_SITES     if f'OHX{t}{s}' in df.columns]
        la_all = [f'OHX{t}{s}' for s in LA_SITES     if f'OHX{t}{s}' in df.columns]
        pc_ix  = [f'OHX{t}{s}' for s in PC_INTERPROX if f'OHX{t}{s}' in df.columns]
        la_ix  = [f'OHX{t}{s}' for s in LA_INTERPROX if f'OHX{t}{s}' in df.columns]
        if pc_all: pc_per_tooth[t] = df[pc_all].max(axis=1)
        if la_all: la_per_tooth[t] = df[la_all].max(axis=1)
        if pc_ix:  pc_interprox[t] = df[pc_ix].max(axis=1)
        if la_ix:  la_interprox[t] = df[la_ix].max(axis=1)

    # Features continuas: peor sitio de los 6 por diente → resume severidad global
    df['PERIO_PD_MEAN'] = pc_per_tooth.mean(axis=1)
    df['PERIO_PD_MAX']  = pc_per_tooth.max(axis=1)
    df['PERIO_LA_MEAN'] = la_per_tooth.mean(axis=1)
    df['PERIO_LA_MAX']  = la_per_tooth.max(axis=1)

    # Clasificación CDC/AAP: contar DIENTES con sitio interproximal sobre umbral
    n_teeth_la4 = (la_interprox >= 4).sum(axis=1)
    n_teeth_la6 = (la_interprox >= 6).sum(axis=1)
    n_teeth_pd5 = (pc_interprox >= 5).sum(axis=1)

    df['PERIO_MODERATE'] = ((n_teeth_la4 >= 2) | (n_teeth_pd5 >= 2)).astype(float)
    df['PERIO_SEVERE']   = ((n_teeth_la6 >= 2) & (n_teeth_pd5 >= 1)).astype(float)

    n = len(df)
    n_mod = (df['PERIO_MODERATE'] == 1).sum()
    n_sev = (df['PERIO_SEVERE'] == 1).sum()
    print(f'  Periodontitis moderada: {n_mod:,} ({n_mod/n*100:.1f}%)')
    print(f'  Periodontitis grave:    {n_sev:,} ({n_sev/n*100:.1f}%)')

    drop_cols = [c for c in ALL_PERIO_COLS + ['OHDPDSTS'] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)

    return df


# ---------------------------------------------------------------------------
def initial_adjustments(df):
    step(4, 'Ajustes iniciales')

    df['RIAGENDR'] = df['RIAGENDR'].map({1: 1, 2: 0})

    # Tabaquismo: 0=nunca, 1=ex, 2=actual
    df['SMK_STATUS'] = np.nan
    df.loc[df['SMQ020'] == 2, 'SMK_STATUS'] = 0
    df.loc[(df['SMQ020'] == 1) & (df['SMQ040'] == 3), 'SMK_STATUS'] = 1
    df.loc[(df['SMQ020'] == 1) & (df['SMQ040'].isin([1,2])), 'SMK_STATUS'] = 2
    df.drop(columns=['SMQ020','SMQ040'], inplace=True)

    df['ALQ101'] = df['ALQ101'].map({1: 1, 2: 0})

    # ALQ130: bebidas/dia solo preguntada a bebedores (skip logic sobre ALQ101).
    # No bebedor (ALQ101=0) -> 0 bebidas/dia, igual que BPQ con diagnóstico.
    if 'ALQ130' in df.columns and 'ALQ101' in df.columns:
        df.loc[df['ALQ101'] == 0, 'ALQ130'] = 0

    df['PAQ650'] = df['PAQ650'].map({1: 1, 2: 0})
    df['PAQ665'] = df['PAQ665'].map({1: 1, 2: 0})

    # BPQ: 1=Si, 2=No -> 1/0
    for var in ['BPQ020', 'BPQ080']:
        if var in df.columns:
            df[var] = df[var].map({1: 1, 2: 0})

    # BPQ050A / BPQ100D: medicacion con skip logic por diagnóstico previo.
    # Si no diagnosticado → no puede tomar esa medicación → 0 (derivado lógicamente).
    # Si diagnosticado pero NaN → genuinamente desconocido → dejar NaN (imputer mediana).
    if 'BPQ050A' in df.columns:
        df['BPQ050A'] = df['BPQ050A'].map({1: 1, 2: 0})
        if 'BPQ020' in df.columns:
            df.loc[df['BPQ020'] == 0, 'BPQ050A'] = 0  # no HTA -> sin med. HTA

    if 'BPQ100D' in df.columns:
        df['BPQ100D'] = df['BPQ100D'].map({1: 1, 2: 0})
        if 'BPQ080' in df.columns:
            df.loc[df['BPQ080'] == 0, 'BPQ100D'] = 0  # no colesterol alto -> sin med. colesterol

    # MCQ enfermedades y antecedentes familiares: 1=Si, 2=No -> 1/0
    for var in ['MCQ010', 'MCQ160E', 'MCQ160A', 'MCQ160L', 'MCQ300C']:
        if var in df.columns:
            df[var] = df[var].map({1: 1, 2: 0})

    # HUQ010 salud general: 1=Excellent -> 4 ... 5=Poor -> 0 (invertir)
    if 'HUQ010' in df.columns:
        df['HUQ010'] = df['HUQ010'].map({1: 4, 2: 3, 3: 2, 4: 1, 5: 0})

    # WHQ030 nominal -> dos dummies (ref = peso correcto, valor 3)
    if 'WHQ030' in df.columns:
        df['WHQ030_SP'] = (df['WHQ030'] == 1).astype(float)  # percibe sobrepeso
        df['WHQ030_BP'] = (df['WHQ030'] == 2).astype(float)  # percibe bajo peso
        df.loc[df['WHQ030'].isna(), ['WHQ030_SP', 'WHQ030_BP']] = np.nan
        df.drop(columns=['WHQ030'], inplace=True)

    print('  Ajustes aplicados.')
    return df


# ---------------------------------------------------------------------------
def build_target(df):
    step(5, 'Construccion de la variable objetivo DIABETES_RISK')

    positive = (df['DIQ010'] == 1) | (df['LBXGH'] >= 6.5)
    negative = (df['DIQ010'] == 2) & ((df['LBXGH'] < 6.5) | df['LBXGH'].isna())

    df['DIABETES_RISK'] = np.nan
    df.loc[positive, 'DIABETES_RISK'] = 1
    df.loc[negative, 'DIABETES_RISK'] = 0

    df.drop(columns=['DIQ010','LBXGH','LBXGLU','WTMEC2YR'],
            inplace=True, errors='ignore')

    n_pos = (df['DIABETES_RISK'] == 1).sum()
    n_neg = (df['DIABETES_RISK'] == 0).sum()
    n_tot = len(df)
    print(f'  Positivos: {n_pos:,} ({n_pos/n_tot*100:.1f}%)  '
          f'Negativos: {n_neg:,} ({n_neg/n_tot*100:.1f}%)')
    return df


# ---------------------------------------------------------------------------
def exclude_records(df):
    step(6, 'Exclusion de registros sin objetivo')
    n_before = len(df)
    df = df[df['DIABETES_RISK'].notna()].copy()
    print(f'  {n_before:,} -> {len(df):,}  (eliminados: {n_before-len(df):,})')
    return df


# ---------------------------------------------------------------------------
def split_and_preprocess(df):
    step(7, 'Split train/test (80/20) + preprocesamiento sklearn')
    X = df.drop(columns=['DIABETES_RISK'])
    y = df['DIABETES_RISK'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)

    num_cols = [c for c in COLS_NUMERIC if c in X_train.columns]
    ord_cols = [c for c in COLS_ORDINAL if c in X_train.columns]
    bin_cols = [c for c in COLS_BINARY  if c in X_train.columns]

    print(f'  Numericas  ({len(num_cols)}): {num_cols}')
    print(f'  Ordinales  ({len(ord_cols)}): {ord_cols}')
    print(f'  Binarias   ({len(bin_cols)}): {bin_cols}')

    preprocessor = ColumnTransformer([
        ('num',    Pipeline([('i', SimpleImputer(strategy='median')),
                             ('s', StandardScaler())]),           num_cols),
        ('ord',    Pipeline([('i', SimpleImputer(strategy='most_frequent')),
                             ('e', OrdinalEncoder(handle_unknown='use_encoded_value',
                                                  unknown_value=-1))]), ord_cols),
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


# ---------------------------------------------------------------------------
def save_artifacts(X_train_df, X_test_df, y_train, y_test, preprocessor):
    step(8, 'Guardado de artefactos')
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


# ---------------------------------------------------------------------------
def main():
    print('\n' + '='*60)
    print('  NHANES 2009-2014 (F+G+H) - PIPELINE ENHANCED')
    print('  Solo participantes con examen periodontal completo')
    print('='*60)
    df = load_and_merge()
    df = replace_missing_codes(df)
    df = derive_periodontal_features(df)
    df = initial_adjustments(df)
    df = build_target(df)
    df = exclude_records(df)
    X_tr, X_te, y_tr, y_te, prep = split_and_preprocess(df)
    save_artifacts(X_tr, X_te, y_tr, y_te, prep)
    print('\n' + '='*60)
    print('  PREPROCESAMIENTO NHANES ENHANCED COMPLETADO')
    print('='*60 + '\n')


if __name__ == '__main__':
    main()
