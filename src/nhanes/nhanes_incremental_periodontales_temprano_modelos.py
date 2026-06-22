"""
nhanes_incremental_periodontales_temprano_modelos.py
====================================================
Analisis complementario NHANES: incorpora las variables
periodontales inmediatamente despues del bloque sociodemografico.

Entrena:
  LR, RF, XGBoost, LightGBM, CatBoost, EBM, AdaBoost, CNB, MLP y SVM.

Salidas: data/processed/nhanes/periodontales_temprano/
  - incremental_modelos_report.txt
  - incremental_modelos_results.csv
  - incremental_modelos_auc_pivot.csv
  - plots/incremental_auc_by_model.png
  - plots/incremental_auc_by_scenario.png
  - plots/roc_final_scenario.png
  - plots/comparacion_aporte_periodontal.png
  - comparacion_periodontales_temprano_vs_tardio.csv
  - models/<escenario>/<modelo>.pkl

Uso:
  python src/nhanes/nhanes_incremental_periodontales_temprano_modelos.py
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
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
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings('ignore')

INPUT_DIR = 'data/processed/nhanes'
OUTPUT_DIR = 'data/processed/nhanes/periodontales_temprano'
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
MODELS_DIR = os.path.join(OUTPUT_DIR, 'models')

RANDOM_SEED = 42
CV_FOLDS = 5

MODELS = ['LR', 'RF', 'XGBoost', 'LightGBM', 'CatBoost', 'EBM', 'AdaBoost', 'CNB', 'MLP', 'SVM']

BLOCKS = [
    {
        'name': '01_sociodemografia',
        'label': 'Sociodemografia + BMI',
        'vars': [
            'RIDAGEYR', 'RIAGENDR', 'DMDEDUC2', 'INDFMPIR',
            'BMXBMI', 'BMXWAIST', 'HUQ010',
        ],
    },
    {
        'name': '02_periodontales',
        'label': '+ Periodontales temprano',
        'vars': [
            'PERIO_PD_MEAN', 'PERIO_PD_MAX',
            'PERIO_LA_MEAN', 'PERIO_LA_MAX',
            'PERIO_MODERATE', 'PERIO_SEVERE',
        ],
    },
    {
        'name': '03_estilo_vida',
        'label': '+ Estilo de vida',
        'vars': [
            'SMK_STATUS', 'ALQ101', 'ALQ130',
            'PAQ650', 'PAQ665', 'PAD680', 'SLD010H',
        ],
    },
    {
        'name': '04_comorbilidades',
        'label': '+ Comorbilidades/riesgo',
        'vars': [
            'BPQ020', 'BPQ080', 'MCQ010', 'MCQ160E', 'MCQ160A',
            'MCQ160L', 'MCQ300C', 'WHQ030_SP', 'WHQ030_BP',
        ],
    },
    {
        'name': '05_medicacion',
        'label': '+ Medicacion',
        'vars': ['BPQ050A', 'BPQ100D'],
    },
]


def step(n, text):
    print(f'\n{"-" * 60}\n  ETAPA {n}: {text}\n{"-" * 60}')


def load_processed():
    step(1, 'Carga de NHANES preprocesado')
    required = ['X_train.parquet', 'X_test.parquet', 'y_train.parquet', 'y_test.parquet']
    missing = [f for f in required if not os.path.exists(os.path.join(INPUT_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f'Faltan artefactos en {INPUT_DIR}: {missing}\n'
            'Ejecuta primero el pipeline principal de NHANES.'
        )

    X_train = pd.read_parquet(os.path.join(INPUT_DIR, 'X_train.parquet'))
    X_test = pd.read_parquet(os.path.join(INPUT_DIR, 'X_test.parquet'))
    y_train = pd.read_parquet(os.path.join(INPUT_DIR, 'y_train.parquet')).squeeze()
    y_test = pd.read_parquet(os.path.join(INPUT_DIR, 'y_test.parquet')).squeeze()

    print(f'  X_train: {X_train.shape}')
    print(f'  X_test : {X_test.shape}')
    print(f'  Positivos train: {y_train.mean() * 100:.1f}%')
    return X_train, X_test, y_train.astype(int), y_test.astype(int)


def scenario_definitions(columns):
    scenarios = []
    active_vars = []
    for block in BLOCKS:
        available = [c for c in block['vars'] if c in columns]
        missing = [c for c in block['vars'] if c not in columns]
        active_vars = active_vars + available
        scenarios.append({
            'name': block['name'],
            'label': block['label'],
            'vars': active_vars.copy(),
            'added_vars': available,
            'missing_added_vars': missing,
        })
    return scenarios


def optimal_threshold_youden(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    idx = np.argmax(tpr - fpr)
    return float(thresholds[idx])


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


def model_proba(model, X):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    raise TypeError(f'El modelo {type(model).__name__} no expone predict_proba.')


def evaluate_all_models(X_train, X_test, y_train, y_test):
    step(2, 'Evaluacion incremental con multiples modelos')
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

    scenarios = scenario_definitions(X_train.columns)
    for scenario in scenarios:
        selected = scenario['vars']
        X_train_s = X_train[selected]
        X_test_s = X_test[selected]
        scenario_dir = os.path.join(MODELS_DIR, scenario['name'])
        os.makedirs(scenario_dir, exist_ok=True)

        print(f'\n  -> {scenario["name"]}: {scenario["label"]} ({len(selected)} features)')
        models = define_models(scale_pos_weight)

        for model_name in MODELS:
            model = models[model_name]
            print(f'     {model_name:<9}', end=' ', flush=True)
            cv_scores = cv_scores_and_threshold(model, X_train_s, y_train, cv)
            model.fit(X_train_s, y_train)
            y_prob = model_proba(model, X_test_s)
            metrics = classification_metrics(y_test, y_prob, cv_scores['threshold'])

            row = {
                'scenario': scenario['name'],
                'scenario_label': scenario['label'],
                'model': model_name,
                'n_features': len(selected),
                'cv_auc_mean': cv_scores['cv_auc_mean'],
                'cv_auc_std': cv_scores['cv_auc_std'],
                'cv_avg_precision_mean': cv_scores['cv_avg_precision_mean'],
                'cv_f1_mean': cv_scores['cv_f1_mean'],
                'added_available_vars': ', '.join(scenario['added_vars']),
                'missing_added_vars': ', '.join(scenario['missing_added_vars']),
            }
            row.update(metrics)
            rows.append(row)

            fname = model_name.lower().replace(' ', '_') + '.pkl'
            joblib.dump(
                {
                    'model': model,
                    'selected_vars': selected,
                    'feature_names': selected,
                    'scenario': scenario['name'],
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
    results['delta_auc_vs_previous'] = (
        results.sort_values(['model', 'scenario'])
        .groupby('model')['ROC-AUC']
        .diff()
        .reindex(results.sort_values(['model', 'scenario']).index)
    )
    # Recalcular de forma estable segun orden original de escenarios por modelo.
    results['delta_auc_vs_previous'] = np.nan
    for model_name in MODELS:
        mask = results['model'] == model_name
        results.loc[mask, 'delta_auc_vs_previous'] = results.loc[mask, 'ROC-AUC'].diff()

    results_path = os.path.join(OUTPUT_DIR, 'incremental_modelos_results.csv')
    results.to_csv(results_path, index=False)

    scenario_order = [s['label'] for s in scenarios]
    auc_pivot = results.pivot(index='scenario_label', columns='model', values='ROC-AUC')
    auc_pivot = auc_pivot.reindex(scenario_order)
    auc_pivot = auc_pivot[MODELS]
    auc_pivot.to_csv(os.path.join(OUTPUT_DIR, 'incremental_modelos_auc_pivot.csv'))
    return results, auc_pivot, final_scenario_probs


def make_plots(results, auc_pivot, final_scenario_probs, y_test):
    step(3, 'Graficos')

    fig, ax = plt.subplots(figsize=(11, 6))
    for model_name in MODELS:
        subset = results[results['model'] == model_name]
        ax.plot(subset['scenario_label'], subset['ROC-AUC'], marker='o', linewidth=1.8, label=model_name)
    ax.set_ylabel('ROC-AUC en test')
    ax.set_title('NHANES - periodontales temprano - AUC incremental por modelo')
    ax.grid(alpha=0.3)
    ax.tick_params(axis='x', rotation=25)
    ax.legend(loc='best', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'incremental_auc_by_model.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('  incremental_auc_by_model.png')

    fig, ax = plt.subplots(figsize=(11, 6))
    auc_pivot.plot(kind='bar', ax=ax)
    ax.set_ylabel('ROC-AUC en test')
    ax.set_title('NHANES - periodontales temprano - comparacion por escenario')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='lower right', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'incremental_auc_by_scenario.png'), dpi=150, bbox_inches='tight')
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
    ax.set_title('Curvas ROC - NHANES - periodontales temprano')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'roc_final_scenario.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('  roc_final_scenario.png')


def save_report(results, auc_pivot):
    step(4, 'Informe')
    lines = [
        'INFORME COMPLEMENTARIO MULTIMODELO - NHANES - PERIODONTALES TEMPRANO',
        '=' * 64,
        '',
        f'Modelos evaluados: {", ".join(MODELS)}',
        f'Validacion cruzada: {CV_FOLDS}-fold estratificada sobre train.',
        'Umbral de clasificacion: indice de Youden aprendido con predicciones out-of-fold de entrenamiento.',
        '',
        'Bloques acumulativos:',
    ]
    cumulative = []
    for block in BLOCKS:
        cumulative.extend(block['vars'])
        lines.append(f'  {block["name"]}: {block["label"]}')
        lines.append(f'    Anade: {", ".join(block["vars"])}')
    lines.append('')

    lines.extend([
        'ROC-AUC EN TEST POR ESCENARIO Y MODELO:',
        auc_pivot.to_string(float_format=lambda x: f'{x:.4f}'),
        '',
        'MEJOR MODELO POR ESCENARIO:',
        f'{"Escenario":<28} {"Modelo":<10} {"AUC":>8} {"Delta":>8} {"F1":>7} {"Sens":>7} {"Espec":>7}',
        '-' * 84,
    ])
    for scenario, group in results.groupby('scenario_label', sort=False):
        best = group.sort_values('ROC-AUC', ascending=False).iloc[0]
        delta = best['delta_auc_vs_previous']
        delta_txt = '' if pd.isna(delta) else f'{delta:+.4f}'
        lines.append(
            f'{scenario:<28} {best["model"]:<10} {best["ROC-AUC"]:>8.4f} '
            f'{delta_txt:>8} {best["F1"]:>7.4f} {best["Sensitivity"]:>7.4f} '
            f'{best["Specificity"]:>7.4f}'
        )

    lines.extend(['', 'RESULTADOS COMPLETOS:'])
    for _, row in results.iterrows():
        delta = row['delta_auc_vs_previous']
        delta_txt = '' if pd.isna(delta) else f'{delta:+.4f}'
        lines.append(
            f'{row["scenario_label"]:<28} {row["model"]:<10} '
            f'CV-AUC={row["cv_auc_mean"]:.4f} Test-AUC={row["ROC-AUC"]:.4f} '
            f'Delta={delta_txt} F1={row["F1"]:.4f}'
        )

    report_path = os.path.join(OUTPUT_DIR, 'incremental_modelos_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'  Informe guardado en: {report_path}')


def compare_with_principal(results):
    step(5, 'Comparacion del aporte periodontal temprano vs tardio')
    principal_path = os.path.join(INPUT_DIR, 'incremental_modelos_results.csv')
    if not os.path.exists(principal_path):
        print(f'  AVISO: no se encontro el incremental principal: {principal_path}')
        return None

    principal = pd.read_csv(principal_path)
    early_base = results[results['scenario'] == '01_sociodemografia'].set_index('model')['ROC-AUC']
    early_perio = results[results['scenario'] == '02_periodontales'].set_index('model')['ROC-AUC']
    late_base = principal[principal['scenario'] == '04_medicacion'].set_index('model')['ROC-AUC']
    late_perio = principal[principal['scenario'] == '05_periodontales'].set_index('model')['ROC-AUC']

    comparison = pd.DataFrame({
        'auc_base_sociodemografia': early_base,
        'auc_con_periodontales_temprano': early_perio,
        'delta_periodontales_temprano': early_perio - early_base,
        'auc_antes_periodontales_tardio': late_base,
        'auc_con_periodontales_tardio': late_perio,
        'delta_periodontales_tardio': late_perio - late_base,
    }).reindex(MODELS)
    comparison.to_csv(
        os.path.join(OUTPUT_DIR, 'comparacion_periodontales_temprano_vs_tardio.csv')
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    comparison[['delta_periodontales_temprano', 'delta_periodontales_tardio']].plot(
        kind='bar', ax=ax, color=['#4472C4', '#ED7D31']
    )
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel('Delta ROC-AUC en test')
    ax.set_title('NHANES - aporte incremental de variables periodontales')
    ax.legend(['Periodontales temprano', 'Periodontales tardio'])
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOTS_DIR, 'comparacion_aporte_periodontal.png'),
        dpi=150,
        bbox_inches='tight',
    )
    plt.close()
    print(comparison.round(4).to_string())
    print('  comparacion_periodontales_temprano_vs_tardio.csv')
    print('  comparacion_aporte_periodontal.png')
    return comparison


def main():
    print('\n' + '=' * 64)
    print('  NHANES - PERIODONTALES TEMPRANO - INCREMENTAL MULTIMODELO')
    print('=' * 64)
    X_train, X_test, y_train, y_test = load_processed()
    results, auc_pivot, final_probs = evaluate_all_models(X_train, X_test, y_train, y_test)
    make_plots(results, auc_pivot, final_probs, y_test)
    save_report(results, auc_pivot)
    compare_with_principal(results)

    print('\n' + '=' * 64)
    print('  AUC test por escenario/modelo')
    print('=' * 64)
    print(auc_pivot.round(4).to_string())
    print(f'\n  Resultados guardados en: {OUTPUT_DIR}\n')


if __name__ == '__main__':
    main()
