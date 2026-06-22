"""
compare_all_datasets.py
========================
Comparativa unificada de TODOS los datasets estudiados en el TFM:
  1. BRFSS 2022 base          (EE.UU., 343 k, 25 features, sin perio)
  2. BRFSS 2022 enhanced      (EE.UU., 343 k, 41 features, sin perio)
  3. BRFSS 2023 base          (EE.UU., 334 k, 30 features, sin perio)
  4. BRFSS 2023 enhanced      (EE.UU., 334 k, 44 features, sin perio)
  5. ESdE 2023                (España, 16 k, 32 features, sin perio)
  6. NHANES 2009-2014 CON     (EE.UU., 9 k, 37 features, CON perio)
  7. NHANES 2009-2014 SIN     (EE.UU., 9 k, 31 features, SIN perio)
  8. NHANES reducido CON      (EE.UU., 9 k, 21 features, CON perio)
  9. NHANES reducido SIN      (EE.UU., 9 k, 15 features, SIN perio)

Modelo de referencia para comparacion justa: LightGBM
(Mismo algoritmo, mismos hiperparametros en todos los datasets)

Salidas: data/processed/comparison_all/
  comparison_all_report.txt
  plots/auc_comparison.png
  plots/roc_all.png
  plots/nhanes_perio_delta.png

Uso:
  python src/compare_all_datasets.py
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, confusion_matrix
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')

OUTPUT_DIR  = 'data/processed/comparison_all'
PLOTS_DIR   = os.path.join(OUTPUT_DIR, 'plots')
RANDOM_SEED = 42
CV_FOLDS    = 5

PERIO_VARS = ['PERIO_PD_MEAN', 'PERIO_PD_MAX', 'PERIO_LA_MEAN',
              'PERIO_LA_MAX', 'PERIO_MODERATE', 'PERIO_SEVERE']

DROP_SIMPLE = [
    'BPXSY1', 'LBXTC',
    'BPQ020', 'BPQ080', 'BPQ100D', 'BPQ050A',
    'MCQ010', 'MCQ160E', 'MCQ160A', 'MCQ160L',
    'DEPRESSION',
]

DATASETS = {
    'BRFSS-2022\nbase':     'data/processed',
    'BRFSS-2022\nenhanced': 'data/processed/brfss2022_enhanced',
    'BRFSS-2023\nbase':     'data/processed/brfss2023',
    'BRFSS-2023\nenhanced': 'data/processed/brfss2023_enhanced',
    'ESdE 2023':            'data/processed/esdea',
    'NHANES\nCON perio':    'data/processed/nhanes',   # se usa tal cual
    'NHANES\nSIN perio':    'data/processed/nhanes',   # se eliminan vars perio
    'NHANES\nreducido CON': 'data/processed/nhanes',   # vars reducidas + CON
    'NHANES\nreducido SIN': 'data/processed/nhanes',   # vars reducidas + SIN
}

PALETTE = [
    '#2c7bb6','#74add1',    # BRFSS 2022
    '#d7191c','#fdae61',    # BRFSS 2023
    '#1a9641',              # ESdE
    '#7b2d8b','#c994c7',    # NHANES full
    '#e08214','#fdb863',    # NHANES reducido
]


def optimal_threshold_youden(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return float(thresholds[np.argmax(tpr - fpr)])


def cv_scores_and_threshold(model, X_train, y_train, cv):
    oof_prob = np.zeros(len(y_train), dtype=float)
    fold_auc = []
    fold_f1 = []

    for train_idx, val_idx in cv.split(X_train, y_train):
        fold_model = clone(model)
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]

        fold_model.fit(X_tr, y_tr)
        val_prob = fold_model.predict_proba(X_val)[:, 1]
        oof_prob[val_idx] = val_prob
        fold_auc.append(roc_auc_score(y_val, val_prob))
        fold_f1.append(f1_score(y_val, (val_prob >= 0.5).astype(int), zero_division=0))

    return {
        'auc_cv': float(np.mean(fold_auc)),
        'std_cv': float(np.std(fold_auc)),
        'f1_cv': float(np.mean(fold_f1)),
        'threshold': optimal_threshold_youden(y_train, oof_prob),
    }


def make_lgbm(scale_pos_weight):
    return LGBMClassifier(
        n_estimators=300, num_leaves=31, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        class_weight='balanced',
        random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1,
    )


def load_dataset(name, path):
    X_train = pd.read_parquet(os.path.join(path, 'X_train.parquet'))
    X_test  = pd.read_parquet(os.path.join(path, 'X_test.parquet'))
    y_train = pd.read_parquet(os.path.join(path, 'y_train.parquet')).squeeze()
    y_test  = pd.read_parquet(os.path.join(path, 'y_test.parquet')).squeeze()

    if 'reducido' in name:
        drop = [c for c in DROP_SIMPLE if c in X_train.columns]
        X_train = X_train.drop(columns=drop, errors='ignore')
        X_test  = X_test.drop(columns=drop,  errors='ignore')

    # Eliminar perio si el nombre contiene 'SIN' (cubre 'SIN perio' y 'reducido SIN')
    if 'SIN' in name:
        perio = [c for c in PERIO_VARS if c in X_train.columns]
        X_train = X_train.drop(columns=perio, errors='ignore')
        X_test  = X_test.drop(columns=perio,  errors='ignore')

    return X_train, X_test, y_train, y_test


def evaluate_dataset(name, path, results_acc):
    print(f'\n  {name.replace(chr(10), " "):<28}', end='', flush=True)
    X_train, X_test, y_train, y_test = load_dataset(name, path)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    spw = neg / pos

    model = make_lgbm(spw)
    cv    = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    cv_scores = cv_scores_and_threshold(model, X_train, y_train, cv)
    auc_cv = cv_scores['auc_cv']
    std_cv = cv_scores['std_cv']

    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    thresh = cv_scores['threshold']
    y_pred = (y_prob >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    auc_test = roc_auc_score(y_test, y_prob)
    f1_test  = f1_score(y_test, y_pred, zero_division=0)
    sens     = tp / (tp + fn) if (tp + fn) > 0 else 0
    espec    = tn / (tn + fp) if (tn + fp) > 0 else 0

    fpr_curve, tpr_curve, _ = roc_curve(y_test, y_prob)

    print(f'n={len(X_train)+len(X_test):>7,}  feat={X_train.shape[1]:>3}  '
          f'AUC-CV={auc_cv:.4f}±{std_cv:.4f}  AUC-test={auc_test:.4f}  F1={f1_test:.4f}')

    results_acc[name] = {
        'n_total':  len(X_train) + len(X_test),
        'n_train':  len(X_train),
        'n_test':   len(X_test),
        'features': X_train.shape[1],
        'pos_pct':  y_train.mean() * 100,
        'AUC_CV':   auc_cv,
        'Std_CV':   std_cv,
        'AUC_test': auc_test,
        'F1':       f1_test,
        'Sens':     sens,
        'Espec':    espec,
        'fpr':      fpr_curve,
        'tpr':      tpr_curve,
    }


def plot_auc_comparison(results):
    names  = list(results.keys())
    aucs   = [results[n]['AUC_test'] for n in names]
    stds   = [results[n]['Std_CV']   for n in names]
    labels = [n.replace('\n', '\n') for n in names]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(names))
    bars = ax.bar(x, aucs, color=PALETTE[:len(names)],
                  edgecolor='white', linewidth=0.5, zorder=3)
    ax.errorbar(x, aucs, yerr=stds, fmt='none', color='#333333',
                capsize=4, linewidth=1.5, zorder=4)

    for bar, auc in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                f'{auc:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    ax.axhline(0.8, color='#e53e3e', linewidth=1.2, linestyle='--',
               label='AUC = 0.80', zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.65, 0.92)
    ax.set_ylabel('AUC (conjunto de test)', fontsize=11)
    ax.set_title('Comparativa AUC — todos los datasets (LightGBM)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.35, zorder=1)

    # separadores visuales por familia de dataset
    for sep in [1.5, 3.5, 4.5, 6.5]:
        ax.axvline(sep, color='#aaaaaa', linewidth=0.8, linestyle=':')

    ax.text(0.75, 0.69, 'BRFSS 2022', fontsize=7.5, color='#555555',
            transform=ax.transData, style='italic')
    ax.text(2.5, 0.69, 'BRFSS 2023', fontsize=7.5, color='#555555',
            transform=ax.transData, style='italic')
    ax.text(4.6, 0.69, 'ESdE', fontsize=7.5, color='#555555',
            transform=ax.transData, style='italic')
    ax.text(5.6, 0.69, 'NHANES\ncompleto', fontsize=7.5, color='#555555',
            transform=ax.transData, style='italic')
    ax.text(7.6, 0.69, 'NHANES\nreducido', fontsize=7.5, color='#555555',
            transform=ax.transData, style='italic')

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'auc_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\n  auc_comparison.png guardado')


def plot_roc_all(results):
    fig, ax = plt.subplots(figsize=(10, 8))
    for (name, r), color in zip(results.items(), PALETTE[:len(results)]):
        label_name = name.replace('\n', ' ')
        ax.plot(r['fpr'], r['tpr'],
                label=f'{label_name} (AUC={r["AUC_test"]:.3f})',
                color=color, linewidth=1.8)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Aleatorio')
    ax.set_xlabel('1 - Especificidad', fontsize=11)
    ax.set_ylabel('Sensibilidad', fontsize=11)
    ax.set_title('Curvas ROC — todos los datasets (LightGBM)',
                 fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'roc_all.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print('  roc_all.png guardado')


def plot_nhanes_perio_delta(results):
    nhanes_pairs = [
        ('NHANES\nCON perio',    'NHANES\nSIN perio',    'Completo\n(37 vs 31 feat)'),
        ('NHANES\nreducido CON', 'NHANES\nreducido SIN', 'Reducido\n(21 vs 15 feat)'),
    ]
    labels, deltas_auc, deltas_f1 = [], [], []
    for con, sin, lbl in nhanes_pairs:
        delta_auc = results[con]['AUC_test'] - results[sin]['AUC_test']
        delta_f1  = results[con]['F1']       - results[sin]['F1']
        labels.append(lbl)
        deltas_auc.append(delta_auc)
        deltas_f1.append(delta_f1)

    x = np.arange(len(labels))
    width = 0.3
    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - width/2, deltas_auc, width, label='Δ AUC',
                color=['#7b2d8b', '#e08214'], edgecolor='white')
    b2 = ax.bar(x + width/2, deltas_f1,  width, label='Δ F1',
                color=['#c994c7', '#fdb863'], edgecolor='white')

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2,
                h + (0.001 if h >= 0 else -0.003),
                f'{h:+.4f}', ha='center', va='bottom', fontsize=8)

    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Δ métrica  (CON − SIN variables periodontales)', fontsize=9)
    ax.set_title('Valor añadido de variables periodontales\n(LightGBM, NHANES 2009-2014)',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.35)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'nhanes_perio_delta.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print('  nhanes_perio_delta.png guardado')


def save_report(results):
    lines = [
        'COMPARATIVA GLOBAL — TODOS LOS DATASETS TFM (LightGBM)',
        '=' * 75, '',
        'Modelo de referencia: LightGBM (n_est=300, lr=0.1, leaves=31, balanced)',
        f'Validacion: {CV_FOLDS}-fold estratificada  |  Umbral: indice de Youden', '',
        f'{"Dataset":<26} {"N_total":>9} {"Feat":>5} {"Pos%":>5} '
        f'{"AUC-CV":>8} {"±":>6} {"AUC-test":>9} {"F1":>7} {"Sens":>7} {"Espec":>7}',
        '-' * 95,
    ]
    for name, r in results.items():
        lines.append(
            f'{name.replace(chr(10), " "):<26} {r["n_total"]:>9,} {r["features"]:>5} '
            f'{r["pos_pct"]:>5.1f} {r["AUC_CV"]:>8.4f} {r["Std_CV"]:>6.4f} '
            f'{r["AUC_test"]:>9.4f} {r["F1"]:>7.4f} {r["Sens"]:>7.4f} {r["Espec"]:>7.4f}'
        )
    lines += [
        '', '',
        'IMPACTO DE VARIABLES PERIODONTALES (NHANES):',
        f'{"Escenario":<26} {"AUC(CON)":>9} {"AUC(SIN)":>9} {"ΔAUC":>8} '
        f'{"F1(CON)":>8} {"F1(SIN)":>8} {"ΔF1":>8}',
        '-' * 80,
    ]
    nhanes_pairs = [
        ('NHANES\nCON perio',    'NHANES\nSIN perio',    'Completo'),
        ('NHANES\nreducido CON', 'NHANES\nreducido SIN', 'Reducido'),
    ]
    for con, sin, lbl in nhanes_pairs:
        a_con = results[con]['AUC_test'];  a_sin = results[sin]['AUC_test']
        f_con = results[con]['F1'];        f_sin = results[sin]['F1']
        lines.append(
            f'{lbl:<26} {a_con:>9.4f} {a_sin:>9.4f} {a_con-a_sin:>+8.4f} '
            f'{f_con:>8.4f} {f_sin:>8.4f} {f_con-f_sin:>+8.4f}'
        )

    path = os.path.join(OUTPUT_DIR, 'comparison_all_report.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'\n  comparison_all_report.txt guardado')


def main():
    print('\n' + '=' * 65)
    print('  COMPARATIVA GLOBAL — TODOS LOS DATASETS (LightGBM)')
    print('=' * 65)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    results = {}

    for name, path in DATASETS.items():
        evaluate_dataset(name, path, results)

    print('\n\n' + '=' * 95)
    print(f'{"Dataset":<26} {"N":>9} {"Feat":>5} {"Pos%":>5} '
          f'{"AUC-CV":>8} {"±":>6} {"AUC-test":>9} {"F1":>7} {"Sens":>7} {"Espec":>7}')
    print('-' * 95)
    for name, r in results.items():
        print(
            f'{name.replace(chr(10), " "):<26} {r["n_total"]:>9,} {r["features"]:>5} '
            f'{r["pos_pct"]:>5.1f} {r["AUC_CV"]:>8.4f} {r["Std_CV"]:>6.4f} '
            f'{r["AUC_test"]:>9.4f} {r["F1"]:>7.4f} {r["Sens"]:>7.4f} {r["Espec"]:>7.4f}'
        )
    print('=' * 95)

    print('\n  Generando graficos...')
    plot_auc_comparison(results)
    plot_roc_all(results)
    plot_nhanes_perio_delta(results)
    save_report(results)

    print('\n' + '=' * 65)
    print('  COMPARATIVA COMPLETADA')
    print('=' * 65 + '\n')


if __name__ == '__main__':
    main()
