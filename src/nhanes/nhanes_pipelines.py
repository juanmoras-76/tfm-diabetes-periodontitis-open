"""
nhanes_pipelines.py
====================
Preprocesamiento unificado de los 8 datasets NHANES 2009-2014.

Escenarios
----------
  labauto_con   Target lab+auto, 33 feat (completo)
  labauto_sin   Target lab+auto, 27 feat (sin perio)
  reducido_con  Target lab+auto, 23 feat (sin lab/comorbilidades, con perio)
  reducido_sin  Target lab+auto, 17 feat (sin lab/comorbilidades, sin perio)
  auto_con      Target principal NHANES: DIQ010=1 OR LBXGH>=6.5, 33 feat
  auto_sin      Target principal sin perio, 27 feat
  redauto_con   Target principal reducido, 23 feat
  redauto_sin   Target principal reducido sin perio, 17 feat

Los escenarios labauto_con y auto_con procesan desde los ficheros XPT brutos.
El resto se derivan de esos dos (carga, filtrado de features, guardado).

Uso
---
  python src/nhanes/nhanes_pipelines.py                    # todos
  python src/nhanes/nhanes_pipelines.py labauto_con        # uno
  python src/nhanes/nhanes_pipelines.py auto_con redauto_sin  # varios
"""

import os, sys, warnings, shutil, joblib, importlib.util
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

_BASE_PATH = os.path.join(os.path.dirname(__file__), 'nhanes_pipeline.py')
_BASE_SPEC = importlib.util.spec_from_file_location('nhanes_pipeline_base', _BASE_PATH)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise ImportError(f'No se pudo cargar el pipeline base NHANES desde {_BASE_PATH}')
_base = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_base)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer

warnings.filterwarnings('ignore')

RANDOM_SEED  = 42
TEST_SIZE    = 0.20
PROCESSED    = 'data/processed'

PERIO_VARS   = ['PERIO_PD_MEAN', 'PERIO_PD_MAX', 'PERIO_LA_MEAN',
                'PERIO_LA_MAX', 'PERIO_MODERATE', 'PERIO_SEVERE']

DROP_SIMPLE  = ['BPQ020', 'BPQ080', 'BPQ100D', 'BPQ050A',
                'MCQ010', 'MCQ160E', 'MCQ160A', 'MCQ160L']

# Orden garantizado: primero los "desde XPT", luego los derivados
SCENARIO_ORDER = [
    'labauto_con', 'auto_con',           # desde XPT (deben ir primero)
    'labauto_sin', 'reducido_con', 'reducido_sin',
    'auto_sin',    'redauto_con',  'redauto_sin',
]

SCENARIO_META = {
    'labauto_con':  {'source': 'raw',         'target': 'labauto', 'drop': []},
    'labauto_sin':  {'source': 'labauto_con', 'target': None,      'drop': PERIO_VARS},
    'reducido_con': {'source': 'labauto_con', 'target': None,      'drop': DROP_SIMPLE},
    'reducido_sin': {'source': 'labauto_con', 'target': None,      'drop': DROP_SIMPLE + PERIO_VARS},
    # "auto_con" se conserva como clave heredada porque escribe en data/processed/nhanes.
    # El target principal actual de NHANES incorpora autoinforme y HbA1c.
    'auto_con':     {'source': 'raw',         'target': 'labauto', 'drop': []},
    'auto_sin':     {'source': 'auto_con',    'target': None,      'drop': PERIO_VARS},
    'redauto_con':  {'source': 'auto_con',    'target': None,      'drop': DROP_SIMPLE},
    'redauto_sin':  {'source': 'auto_con',    'target': None,      'drop': DROP_SIMPLE + PERIO_VARS},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def out_dir(name):
    if name == 'auto_con':
        return os.path.join(PROCESSED, 'nhanes')
    return os.path.join(PROCESSED, f'nhanes_{name}')


def scenario_label(name):
    return 'nhanes' if name == 'auto_con' else f'nhanes_{name}'


def _banner(name, meta):
    print(f'\n{"="*62}')
    print(f'  PIPELINE: {scenario_label(name)}')
    src = meta["source"]
    tgt = meta["target"] or "heredado"
    print(f'  Fuente: {src}  |  Target: {tgt}  |  Drop: {len(meta["drop"])} vars')
    print(f'{"="*62}')


# ---------------------------------------------------------------------------
# Construcción del target (2 variantes)
# ---------------------------------------------------------------------------

def _build_target_labauto(df):
    """Positivo: DIQ010=1 O LBXGH>=6.5 / Negativo: DIQ010=2 AND LBXGH<6.5."""
    _base.step(5, 'Target: LAB+AUTO (DIQ010=1 OR LBXGH>=6.5)')
    pos = (df['DIQ010'] == 1) | (df['LBXGH'] >= 6.5)
    neg = (df['DIQ010'] == 2) & ((df['LBXGH'] < 6.5) | df['LBXGH'].isna())
    df['DIABETES_RISK'] = np.nan
    df.loc[pos, 'DIABETES_RISK'] = 1
    df.loc[neg, 'DIABETES_RISK'] = 0
    df.drop(columns=['DIQ010', 'LBXGH', 'LBXGLU', 'WTMEC2YR'],
            inplace=True, errors='ignore')
    n = len(df); n1 = int((df['DIABETES_RISK'] == 1).sum()); n0 = int((df['DIABETES_RISK'] == 0).sum())
    print(f'  Positivos: {n1:,} ({n1/n*100:.1f}%)  Negativos: {n0:,} ({n0/n*100:.1f}%)')
    return df


def _build_target_auto(df):
    """Positivo: DIQ010=1 / Negativo: DIQ010=2."""
    _base.step(5, 'Target: AUTODECLARADA (DIQ010=1 vs DIQ010=2)')
    df['DIABETES_RISK'] = np.nan
    df.loc[df['DIQ010'] == 1, 'DIABETES_RISK'] = 1.0
    df.loc[df['DIQ010'] == 2, 'DIABETES_RISK'] = 0.0
    excl = len(df) - int((df['DIABETES_RISK'] == 1).sum()) - int((df['DIABETES_RISK'] == 0).sum())
    df.drop(columns=['DIQ010', 'LBXGH', 'LBXGLU', 'WTMEC2YR'],
            inplace=True, errors='ignore')
    n = len(df); n1 = int((df['DIABETES_RISK'] == 1).sum()); n0 = int((df['DIABETES_RISK'] == 0).sum())
    print(f'  Positivos: {n1:,} ({n1/n*100:.1f}%)  Negativos: {n0:,} ({n0/n*100:.1f}%)')
    print(f'  Excluidos (gestacional/NaN): {excl:,}')
    return df


# ---------------------------------------------------------------------------
# Split + preprocesamiento (igual para ambos targets)
# ---------------------------------------------------------------------------

def _split_and_preprocess(df, output):
    _base.step(7, f'Split 80/20 + preprocesamiento  ->  {output}')
    X = df.drop(columns=['DIABETES_RISK'])
    y = df['DIABETES_RISK'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)

    num_cols = [c for c in _base.COLS_NUMERIC if c in X_train.columns]
    ord_cols = [c for c in _base.COLS_ORDINAL if c in X_train.columns]
    bin_cols = [c for c in _base.COLS_BINARY  if c in X_train.columns]

    transformers = [
        ('num',    Pipeline([('i', SimpleImputer(strategy='median')),
                             ('s', StandardScaler())]),           num_cols),
        ('ord',    Pipeline([('i', SimpleImputer(strategy='most_frequent')),
                             ('e', OrdinalEncoder(handle_unknown='use_encoded_value',
                                                  unknown_value=-1))]), ord_cols),
        ('binary', Pipeline([('i', SimpleImputer(strategy='most_frequent'))]), bin_cols),
    ]

    prep = ColumnTransformer(transformers, remainder='drop',
                             verbose_feature_names_out=False)
    X_tr = pd.DataFrame(prep.fit_transform(X_train), columns=prep.get_feature_names_out())
    X_te = pd.DataFrame(prep.transform(X_test),      columns=prep.get_feature_names_out())

    print(f'  Train: {X_tr.shape}  |  Test: {X_te.shape}')
    print(f'  Positivos train: {y_train.mean()*100:.1f}%  |  Missings: {X_tr.isnull().sum().sum()}')

    os.makedirs(output, exist_ok=True)
    os.makedirs(os.path.join(output, 'plots'),  exist_ok=True)
    os.makedirs(os.path.join(output, 'models'), exist_ok=True)
    X_tr.to_parquet(os.path.join(output, 'X_train.parquet'), index=False)
    X_te.to_parquet(os.path.join(output, 'X_test.parquet'),  index=False)
    y_train.to_frame().to_parquet(os.path.join(output, 'y_train.parquet'), index=False)
    y_test.to_frame().to_parquet(os.path.join(output, 'y_test.parquet'),   index=False)
    joblib.dump(prep, os.path.join(output, 'preprocessor.pkl'))
    print(f'  Guardado en: {output}')


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def _run_from_raw(name, target_type):
    output = out_dir(name)
    df = _base.load_and_merge()
    df = _base.replace_missing_codes(df)
    df = _base.derive_periodontal_features(df)
    df = _base.initial_adjustments(df)
    if target_type == 'labauto':
        df = _build_target_labauto(df)
    else:
        df = _build_target_auto(df)
    df = _base.exclude_records(df)
    _split_and_preprocess(df, output)


def _run_derived(name, source_name, drop_cols):
    src = out_dir(source_name)
    dst = out_dir(name)

    for req in ['X_train.parquet', 'X_test.parquet',
                'y_train.parquet', 'y_test.parquet']:
        if not os.path.exists(os.path.join(src, req)):
            raise FileNotFoundError(
                f'Falta {req} en {src}. '
                f'Ejecuta primero: python src/nhanes/nhanes_pipelines.py {source_name}')

    X_tr = pd.read_parquet(os.path.join(src, 'X_train.parquet'))
    X_te = pd.read_parquet(os.path.join(src, 'X_test.parquet'))

    present = [c for c in drop_cols if c in X_tr.columns]
    X_tr = X_tr.drop(columns=present, errors='ignore')
    X_te = X_te.drop(columns=present, errors='ignore')

    print(f'\n  Fuente : {src}  ({pd.read_parquet(os.path.join(src,"X_train.parquet")).shape[1]} feat)')
    print(f'  Destino: {dst}  ({X_tr.shape[1]} feat)')
    print(f'  Eliminadas: {len(present)}  {present}')

    os.makedirs(dst, exist_ok=True)
    os.makedirs(os.path.join(dst, 'plots'),  exist_ok=True)
    os.makedirs(os.path.join(dst, 'models'), exist_ok=True)
    X_tr.to_parquet(os.path.join(dst, 'X_train.parquet'), index=False)
    X_te.to_parquet(os.path.join(dst, 'X_test.parquet'),  index=False)
    shutil.copy2(os.path.join(src, 'y_train.parquet'), os.path.join(dst, 'y_train.parquet'))
    shutil.copy2(os.path.join(src, 'y_test.parquet'),  os.path.join(dst, 'y_test.parquet'))
    print(f'  Guardado en: {dst}')


def run_scenario(name):
    if name not in SCENARIO_META:
        raise ValueError(f'Escenario desconocido: {name}. '
                         f'Opciones: {list(SCENARIO_META.keys())}')
    meta = SCENARIO_META[name]
    _banner(name, meta)
    if meta['source'] == 'raw':
        _run_from_raw(name, meta['target'])
    else:
        _run_derived(name, meta['source'], meta['drop'])
    print(f'\n  {scenario_label(name)} completado.')


def main(names=None):
    if names is None:
        names = SCENARIO_ORDER
    # Garantizar que los "raw" van primero si se piden junto con derivados
    raw   = [n for n in names if SCENARIO_META[n]['source'] == 'raw']
    deriv = [n for n in names if SCENARIO_META[n]['source'] != 'raw']
    for n in raw + deriv:
        run_scenario(n)
    print(f'\n{"="*62}')
    print(f'  TODOS LOS PIPELINES COMPLETADOS ({len(raw)+len(deriv)} escenarios)')
    print(f'{"="*62}\n')


if __name__ == '__main__':
    args = sys.argv[1:]
    main(args if args else None)
