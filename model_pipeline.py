"""
SeizGuard-GBM | Modül 2: Model Pipeline v2
GridSearchCV ile hiperparametre optimizasyonu eklenmiş versiyon.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# --- SABITLER ---
FEATURES = ['age', 'cortex_proximity', 'tumor_volume_cm3',
            'multifocal', 'flair_energy', 'flair_entropy', 'location_enc']

FEATURE_LABELS = ['Yaş', 'Korteks Yakınlığı', 'Tümör Hacmi',
                  'Multifokal', 'FLAIR Energy', 'FLAIR Entropy', 'Lokasyon']

LOCATION_MAP = {'Frontal': 0, 'Temporal': 1, 'Parietal': 2,
                'Occipital': 3, 'Deep': 4}


def load_and_prepare(csv_path: str) -> tuple:
    """Veriyi yükler, kodlar ve train/test olarak böler."""
    df = pd.read_csv(csv_path)
    df['location_enc'] = df['location'].map(LOCATION_MAP)

    X = df[FEATURES]
    y = df['seizure']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    sm = SMOTE(random_state=42)
    X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)

    print(f"Eğitim seti: {X_train_bal.shape[0]} örnek (SMOTE sonrası)")
    print(f"Test seti:   {X_test.shape[0]} örnek")
    print(f"Nöbet oranı (test): {y_test.mean():.1%}")

    return X_train_bal, X_test, y_train_bal, y_test, X, y


def optimize_random_forest(X_train, y_train):
    """GridSearchCV ile Random Forest hiperparametre optimizasyonu."""
    print("\nGridSearchCV çalışıyor — bu 2-4 dakika sürebilir...")

    param_grid = {
        'n_estimators':      [100, 200, 300],
        'max_depth':         [4, 6, 8, 10],
        'min_samples_leaf':  [2, 3, 5],
        'max_features':      ['sqrt', 'log2']
    }

    rf_base = RandomForestClassifier(random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        rf_base,
        param_grid,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"\nEn iyi parametreler: {grid_search.best_params_}")
    print(f"En iyi CV AUC:       {grid_search.best_score_:.3f}")

    return grid_search.best_estimator_


def optimize_xgboost(X_train, y_train):
    """GridSearchCV ile XGBoost hiperparametre optimizasyonu."""
    print("\nXGBoost GridSearchCV çalışıyor...")

    param_grid = {
        'n_estimators':  [100, 200, 300],
        'max_depth':     [3, 4, 5],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample':     [0.8, 1.0]
    }

    xgb_base = XGBClassifier(
        eval_metric='logloss',
        random_state=42,
        verbosity=0
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        xgb_base,
        param_grid,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=0
    )

    grid_search.fit(X_train, y_train)

    print(f"En iyi XGBoost parametreler: {grid_search.best_params_}")
    print(f"En iyi XGBoost CV AUC:       {grid_search.best_score_:.3f}")

    return grid_search.best_estimator_


def evaluate_models(rf, xgb, X_test, y_test):
    """Her iki modeli değerlendirir ve ROC eğrisini çizer."""
    os.makedirs("outputs", exist_ok=True)

    y_pred_rf  = rf.predict_proba(X_test)[:, 1]
    y_pred_xgb = xgb.predict_proba(X_test)[:, 1]

    auc_rf  = roc_auc_score(y_test, y_pred_rf)
    auc_xgb = roc_auc_score(y_test, y_pred_xgb)

    print(f"\n--- Test Seti Sonuçları ---")
    print(f"Random Forest AUC: {auc_rf:.3f}")
    print(f"XGBoost AUC:       {auc_xgb:.3f}")
    print(f"Kazanan model:     {'Random Forest' if auc_rf >= auc_xgb else 'XGBoost'}")

    fpr_rf,  tpr_rf,  _ = roc_curve(y_test, y_pred_rf)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_pred_xgb)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr_rf,  tpr_rf,  color='#7F77DD', lw=2,
             label=f'Random Forest (AUC = {auc_rf:.3f})')
    plt.plot(fpr_xgb, tpr_xgb, color='#1D9E75', lw=2,
             label=f'XGBoost (AUC = {auc_xgb:.3f})')
    plt.plot([0, 1], [0, 1], '--', color='#B4B2A9')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Eğrisi — SeizGuard-GBM')
    plt.legend()
    plt.tight_layout()
    plt.savefig('outputs/roc_comparison.png', dpi=150)
    plt.close()
    print("ROC eğrisi kaydedildi: outputs/roc_comparison.png")

    return auc_rf, auc_xgb, y_pred_rf, y_pred_xgb


def run_shap_analysis(model, X_test, model_name="RandomForest"):
    """SHAP analizi yapar ve özellik önem grafiğini kaydeder."""
    os.makedirs("outputs", exist_ok=True)

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    if isinstance(shap_values, list):
        sv = shap_values[1]
    elif shap_values.ndim == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    X_labeled = X_test.copy()
    X_labeled.columns = FEATURE_LABELS

    plt.figure(figsize=(9, 5))
    shap.summary_plot(sv, X_labeled, show=False)
    plt.title(f'SHAP Özellik Etki Analizi — {model_name}')
    plt.tight_layout()
    plt.savefig(f'outputs/shap_{model_name.lower()}.png', dpi=150)
    plt.close()
    print(f"SHAP grafiği kaydedildi: outputs/shap_{model_name.lower()}.png")

    return sv


if __name__ == "__main__":
    print("=== SeizGuard-GBM Model Pipeline v2 ===\n")

    # 1. Veri yükle
    X_train, X_test, y_train, y_test, X_full, y_full = load_and_prepare(
        "data/synthetic_cohort.csv"
    )

    # 2. Optimize et
    rf  = optimize_random_forest(X_train, y_train)
    xgb = optimize_xgboost(X_train, y_train)

    # 3. Değerlendir
    evaluate_models(rf, xgb, X_test, y_test)

    # 4. SHAP analizi
    run_shap_analysis(rf, X_test, model_name="RandomForest")

    print("\n=== Pipeline tamamlandı ===")
    print("Çıktılar: outputs/ klasöründe")