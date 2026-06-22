"""
esdea_incremental_modelos.py
============================
Analisis incremental por bloques para ESdE 2023 con varios modelos.

Entrena:
  LR, RF, XGBoost, LightGBM, CatBoost, EBM, AdaBoost, CNB, MLP y SVM.

Salidas: data/processed/esdea/
  - incremental_modelos_report.txt
  - incremental_modelos_results.csv
  - incremental_modelos_auc_pivot.csv
  - plots/incremental_auc_by_model.png
  - plots/incremental_auc_by_scenario.png
  - plots/roc_final_scenario.png
  - models/<escenario>/<modelo>.pkl

Uso:
  python src/esdea/esdea_incremental_modelos.py
"""

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC

from esdea_pipeline import (
    XPT_PATH,
    RANDOM_SEED,
    TEST_SIZE,
    load_data,
    replace_missing_codes,
    initial_adjustments,
    build_target,
    exclude_records,
    COLS_NUMERIC,
    COLS_ORDINAL,
    COLS_OHE,
    COLS_BINARY,
)

warnings.filterwarnings('ignore')

OUTPUT_DIR = 'data/processed/esdea'
PLOTS_DIR  = os.path.join(OUTPUT_DIR, 'plots')
MODELS_DIR = os.path.join(OUTPUT_DIR, 'models')
CV_FOLDS = 5

MODELS = ['LR', 'RF', 'XGBoost', 'LightGBM', 'CatBoost', 'EBM', 'AdaBoost', 'CNB', 'MLP', 'SVM']

BLOCKS = [
    {
        'name': '01_sociodemografia',
        'label': 'Sociodemografia + BMI',
        'vars': ['EDADa', 'SEXOa', 'NIVEST', 'CLASE_PR', 'BMI'],
    },
    {
        'name': '02_estilo_vida',
        'label': '+ Estilo de vida',
        'vars': ['O2', 'Q1', 'R1', 'CMD1', 'R3'],
    },
    {
        'name': '03_comorbilidades',
        'label': '+ Comorbilidades',
        'vars': [
            'C1', 'CUADROS_DEPRESIVOS',
            'C5a_1', 'C5a_2', 'C5a_6', 'C5a_10',
            'C5a_15', 'C5a_21', 'C5a_24', 'C5a_30',
        ],
    },
    {
        'name': '04_acceso_medicacion',
        'label': '+ Acceso/medicacion',
        'vars': ['I1', 'K3_12a', 'K3_18a', 'M3_1', 'M3_2', 'L1', 'L6'],
    },
    {
        'name': '05_salud_oral',
        'label': '+ Salud oral',
        'vars': ['C4', 'I14', 'I17_2', 'I17_4', 'I17_5', 'I17_7'],
    },
]


def step(n, text):
    print(f'\n{"-" * 60}\n  ETAPA {n}: {text}\n{"-" * 60}')


def scenario_definitions():
    scenarios = []
    active_vars = []
    for block in BLOCKS:
        active_vars = active_vars + block['vars']
        scenarios.append({
            'name': block['name'],
            'label': block['label'],
            'vars': active_vars.copy(),
            'added_vars': block['vars'],
        })
    return scenarios


def load_clean_dataset():
    step(1, 'Carga y limpieza comun ESdE')
    df = load_data(XPT_PATH)
    df = replace_missing_codes(df)
    df = initial_adjustments(df)
    df = build_target(df)
    return exclude_records(df)


def make_preprocessor(columns):
    num_cols = [c for c in COLS_NUMERIC if c in columns]
    ord_cols = [c for c in COLS_ORDINAL if c in columns]
    ohe_cols = [c for c in COLS_OHE if c in columns]
    bin_cols = [c for c in COLS_BINARY if c in columns]

    return ColumnTransformer([
        ('num', SklearnPipeline([
            ('i', SimpleImputer(strategy='median')),
            ('s', StandardScaler()),
        ]), num_cols),
        ('ord', SklearnPipeline([
            ('i', SimpleImputer(strategy='most_frequent')),
            ('e', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
        ]), ord_cols),
        ('ohe', SklearnPipeline([
            ('i', SimpleImputer(strategy='most_frequent')),
            ('e', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')),
        ]), ohe_cols),
        ('binary', SklearnPipeline([
            ('i', SimpleImputer(strategy='most_frequent')),
        ]), bin_cols),
    ], remainder='drop', verbose_feature_names_out=False)


def fit_transform_scenario(X_train, X_test, scenario):
    selected = [c for c in scenario['vars'] if c in X_train.columns]
    missing = [c for c in scenario['vars'] if c not in X_train.columns]
    if missing:
        print(f'    AVISO variables no encontradas: {missing}')

    preprocessor = make_preprocessor(selected)
    X_train_p = preprocessor.fit_transform(X_train[selected])
    X_test_p = preprocessor.transform(X_test[selected])
    feature_names = preprocessor.get_feature_names_out()
    return (
        selected,
        pd.DataFrame(X_train_p, columns=feature_names),
        pd.DataFrame(X_test_p, columns=feature_names),
        preprocessor,
    )


def optimal_threshold_youden(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    idx = np.argmax(tpr - fpr)
    return float(thresholds[idx])


def model_proba(model, X):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    raise TypeError(f'El modelo {type(model).__name__} no expone predict_proba.')


def define_models(scale_pos_weight):
    return {
        'LR': LogisticRegression(
            C=1.0,
            class_weight='balanced',
            max_iter=1000,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        'RF': RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            class_weight='balanced',
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        'XGBoost': XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=0,
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=300,
            num_leaves=31,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight='balanced',
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=-1,
        ),
        'CatBoost': CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.1,
            auto_class_weights='Balanced',
            loss_function='Logloss',
            eval_metric='AUC',
            random_seed=RANDOM_SEED,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        ),
        'EBM': ExplainableBoostingClassifier(
            interactions=5,
            max_bins=256,
            max_interaction_bins=32,
            outer_bags=4,
            max_rounds=800,
            early_stopping_rounds=50,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        'AdaBoost': AdaBoostClassifier(
            n_estimators=200,
            learning_rate=1.0,
            random_state=RANDOM_SEED,
        ),
        'CNB': SklearnPipeline([
            ('scaler', MinMaxScaler()),
            ('clf', ComplementNB(alpha=1.0)),
        ]),
        'MLP': MLPClassifier(
            hidden_layer_sizes=(100, 50),
            max_iter=300,
            early_stopping=True,
            random_state=RANDOM_SEED,
        ),
        'SVM': CalibratedClassifierCV(
            LinearSVC(
                C=1.0,
                class_weight='balanced',
                max_iter=2000,
                random_state=RANDOM_SEED,
            ),
            cv=3,
        ),
    }


def cv_scores_and_threshold(model, X_train, y_train, cv):
    oof_prob = np.zeros(len(y_train), dtype=float)
    fold_auc = []
    fold_ap = []
    fold_f1 = []

    for train_idx, val_idx in cv.split(X_train, y_train):
        fold_model = clone(model)
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]

        fold_model.fit(X_tr, y_tr)
        val_prob = model_proba(fold_model, X_val)
        oof_prob[val_idx] = val_prob
        fold_auc.append(roc_auc_score(y_val, val_prob))
        fold_ap.append(average_precision_score(y_val, val_prob))
        fold_f1.append(f1_score(y_val, (val_prob >= 0.5).astype(int), zero_division=0))

    threshold = optimal_threshold_youden(y_train, oof_prob)
    return {
        'cv_auc_mean': float(np.mean(fold_auc)),
        'cv_auc_std': float(np.std(fold_auc)),
        'cv_avg_precision_mean': float(np.mean(fold_ap)),
        'cv_f1_mean': float(np.mean(fold_f1)),
        'threshold': threshold,
    }


def classification_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        'ROC-AUC': roc_auc_score(y_true, y_prob),
        'Avg Precision': average_precision_score(y_true, y_prob),
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'Sensitivity': sensitivity,
        'Specificity': specificity,
        'Threshold Youden': threshold,
        'threshold_source': 'train_oof_youden',
    }


def evaluate_all_models(df):
    step(2, 'Split comun y evaluacion incremental con multiples modelos')
    X = df.drop(columns=['DIABETES_RISK'])
    y = df['DIABETES_RISK'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos
    print(f'  scale_pos_weight (XGBoost): {scale_pos_weight:.2f}')
    print(f'  Modelos: {", ".join(MODELS)}')

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    final_scenario_probs = {}
    scenarios = scenario_definitions()

    for scenario in scenarios:
        selected, X_train_p, X_test_p, preprocessor = fit_transform_scenario(
            X_train, X_test, scenario,
        )
        scenario_dir = os.path.join(MODELS_DIR, scenario['name'])
        os.makedirs(scenario_dir, exist_ok=True)

        print(f'\n  -> {scenario["name"]}: {scenario["label"]} '
              f'({X_train_p.shape[1]} features tras preprocesado)')
        models = define_models(scale_pos_weight)

        for model_name in MODELS:
            model = models[model_name]
            print(f'     {model_name:<9}', end=' ', flush=True)
            cv_scores = cv_scores_and_threshold(model, X_train_p, y_train, cv)
            model.fit(X_train_p, y_train)
            y_prob = model_proba(model, X_test_p)
            metrics = classification_metrics(y_test, y_prob, cv_scores['threshold'])

            row = {
                'scenario':          scenario['name'],
                'scenario_label':    scenario['label'],
                'model':             model_name,
                'n_features':        X_train_p.shape[1],
                'cv_auc_mean':       cv_scores['cv_auc_mean'],
                'cv_auc_std':        cv_scores['cv_auc_std'],
                'cv_avg_precision_mean': cv_scores['cv_avg_precision_mean'],
                'cv_f1_mean':        cv_scores['cv_f1_mean'],
            }
            row.update(metrics)
            rows.append(row)

            fname = model_name.lower().replace(' ', '_') + '.pkl'
            joblib.dump(
                {
                    'model':          model,
                    'preprocessor':   preprocessor,
                    'selected_vars':  selected,
                    'feature_names':  X_train_p.columns.tolist(),
                    'scenario':       scenario['name'],
                    'scenario_label': scenario['label'],
                },
                os.path.join(scenario_dir, fname),
            )

            if scenario == scenarios[-1]:
                final_scenario_probs[model_name] = y_prob

            print(
                f'CV-AUC={row["cv_auc_mean"]:.4f} '
                f'Test-AUC={metrics["ROC-AUC"]:.4f} F1={metrics["F1"]:.4f}',
                flush=True,
            )

    results = pd.DataFrame(rows)
    results['delta_auc_vs_previous'] = np.nan
    for model_name in MODELS:
        mask = results['model'] == model_name
        results.loc[mask, 'delta_auc_vs_previous'] = results.loc[mask, 'ROC-AUC'].diff()

    results.to_csv(os.path.join(OUTPUT_DIR, 'incremental_modelos_results.csv'), index=False)

    scenario_order = [s['label'] for s in scenarios]
    auc_pivot = results.pivot(index='scenario_label', columns='model', values='ROC-AUC')
    auc_pivot = auc_pivot.reindex(scenario_order)
    auc_pivot = auc_pivot[MODELS]
    auc_pivot.to_csv(os.path.join(OUTPUT_DIR, 'incremental_modelos_auc_pivot.csv'))

    return results, auc_pivot, final_scenario_probs, y_test


def make_plots(results, auc_pivot, final_scenario_probs, y_test):
    step(3, 'Graficos')

    fig, ax = plt.subplots(figsize=(11, 6))
    for model_name in MODELS:
        subset = results[results['model'] == model_name]
        ax.plot(subset['scenario_label'], subset['ROC-AUC'],
                marker='o', linewidth=1.8, label=model_name)
    ax.set_ylabel('ROC-AUC en test')
    ax.set_title('ESdE 2023 - AUC incremental por modelo')
    ax.grid(alpha=0.3)
    ax.tick_params(axis='x', rotation=25)
    ax.legend(loc='best', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'incremental_auc_by_model.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print('  incremental_auc_by_model.png')

    best_rows = []
    for scenario_label in auc_pivot.index:
        group = results[results['scenario_label'] == scenario_label]
        best_rows.append(group.sort_values('ROC-AUC', ascending=False).iloc[0])
    best_by_scenario = pd.DataFrame(best_rows)

    fig, ax = plt.subplots(figsize=(11, 6))
    x = range(len(best_by_scenario))
    bars = ax.bar(x, best_by_scenario['ROC-AUC'], color='#3B6EA8')
    ax.set_xticks(list(x))
    ax.set_xticklabels(best_by_scenario['scenario_label'], rotation=25, ha='right')
    for bar, (_, row) in zip(bars, best_by_scenario.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.002,
            row['model'],
            ha='center',
            va='bottom',
            fontsize=8,
        )
    ax.set_xlabel('Escenario incremental')
    ax.set_ylabel('ROC-AUC en test')
    ax.set_title('ESdE 2023 - modelo ganador por escenario incremental')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'incremental_auc_by_scenario.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print('  incremental_auc_by_scenario.png')

    fig, ax = plt.subplots(figsize=(8, 6))
    for model_name, y_prob in final_scenario_probs.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, linewidth=1.7, label=f'{model_name} (AUC={auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Aleatorio')
    ax.set_xlabel('1 - Especificidad')
    ax.set_ylabel('Sensibilidad')
    ax.set_title('Curvas ROC - escenario completo ESdE 2023')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'roc_final_scenario.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print('  roc_final_scenario.png')


def save_report(results, auc_pivot):
    step(4, 'Informe')
    lines = [
        'INFORME INCREMENTAL MULTIMODELO - ESdE 2023',
        '=' * 58,
        '',
        f'Modelos evaluados: {", ".join(MODELS)}',
        f'Validacion cruzada: {CV_FOLDS}-fold estratificada sobre train.',
        'Umbral de clasificacion: indice de Youden aprendido con predicciones out-of-fold de entrenamiento.',
        '',
        'Bloques acumulativos:',
    ]
    for block in BLOCKS:
        lines.append(f'  {block["name"]}: {block["label"]}')
        lines.append(f'    Anade: {", ".join(block["vars"])}')
    lines.extend([
        '',
        'ROC-AUC EN TEST POR ESCENARIO Y MODELO:',
        auc_pivot.to_string(float_format=lambda x: f'{x:.4f}'),
        '',
        'MEJOR MODELO POR ESCENARIO:',
        f'{"Escenario":<26} {"Modelo":<10} {"AUC":>8} {"Delta":>8} {"F1":>7} {"Sens":>7} {"Espec":>7}',
        '-' * 82,
    ])
    for scenario, group in results.groupby('scenario_label', sort=False):
        best = group.sort_values('ROC-AUC', ascending=False).iloc[0]
        delta = best['delta_auc_vs_previous']
        delta_txt = '' if pd.isna(delta) else f'{delta:+.4f}'
        lines.append(
            f'{scenario:<26} {best["model"]:<10} {best["ROC-AUC"]:>8.4f} '
            f'{delta_txt:>8} {best["F1"]:>7.4f} {best["Sensitivity"]:>7.4f} '
            f'{best["Specificity"]:>7.4f}'
        )

    lines.extend(['', 'RESULTADOS COMPLETOS:'])
    for _, row in results.iterrows():
        delta = row['delta_auc_vs_previous']
        delta_txt = '' if pd.isna(delta) else f'{delta:+.4f}'
        lines.append(
            f'{row["scenario_label"]:<26} {row["model"]:<10} '
            f'CV-AUC={row["cv_auc_mean"]:.4f} Test-AUC={row["ROC-AUC"]:.4f} '
            f'Delta={delta_txt} F1={row["F1"]:.4f}'
        )

    report_path = os.path.join(OUTPUT_DIR, 'incremental_modelos_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'  Informe guardado en: {report_path}')


def main():
    print('\n' + '=' * 60)
    print('  ESdE 2023 - INCREMENTAL MULTIMODELO')
    print('=' * 60)
    df = load_clean_dataset()
    results, auc_pivot, final_probs, y_test = evaluate_all_models(df)
    make_plots(results, auc_pivot, final_probs, y_test)
    save_report(results, auc_pivot)

    print('\n' + '=' * 60)
    print('  AUC test por escenario/modelo')
    print('=' * 60)
    print(auc_pivot.round(4).to_string())
    print(f'\n  Resultados guardados en: {OUTPUT_DIR}\n')


if __name__ == '__main__':
    main()
