"""
SeizGuard-GBM | Model Evaluation
=================================
Evaluates the Random Forest classifier on the literature-parameterised
synthetic cohort (synthetic_generator.generate_gbm_cohort).

Outputs
-------
  - Test AUC   (held-out 20 % split, stratified)
  - 5-fold CV AUC  (StratifiedKFold on the full dataset, pre-SMOTE)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline   # SMOTE-aware pipeline

from synthetic_generator import generate_gbm_cohort

# ── Feature set (must match app.py FEATURES exactly) ─────────────────────────
FEATURES = [
    'age', 'cortex_proximity', 'tumor_volume_cm3',
    'multifocal', 'flair_energy', 'flair_entropy',
    'location_enc', 'p53_overexpression', 'eor_enc',
]
LOCATION_MAP = {'Frontal': 0, 'Temporal': 1, 'Parietal': 2, 'Occipital': 3, 'Deep': 4}


def main() -> None:
    print("=" * 56)
    print("  SeizGuard-GBM | Random Forest AUC Evaluation")
    print("=" * 56)

    # ── 1. Generate cohort ────────────────────────────────────────────────────
    print("\n[1/4]  Generating synthetic cohort (n=500) …")
    df = generate_gbm_cohort(n_patients=500, random_state=42)
    df['location_enc'] = df['location'].map(LOCATION_MAP)

    X = df[FEATURES]
    y = df['seizure']

    print(f"       Seizure rate: {y.mean():.1%}  "
          f"(positive={y.sum()}, negative={len(y)-y.sum()})")

    # ── 2. Train / test split ─────────────────────────────────────────────────
    print("\n[2/4]  Splitting 80 / 20 (stratified) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # SMOTE on training fold only
    sm = SMOTE(random_state=42)
    X_bal, y_bal = sm.fit_resample(X_train, y_train)
    print(f"       Train (post-SMOTE): {X_bal.shape[0]} samples  "
          f"| Test: {X_test.shape[0]} samples")

    # ── 3. Fit & test AUC ────────────────────────────────────────────────────
    print("\n[3/4]  Fitting Random Forest …")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=5,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_bal, y_bal)

    y_prob    = rf.predict_proba(X_test)[:, 1]
    test_auc  = roc_auc_score(y_test, y_prob)

    # ── 4. 5-fold CV AUC (SMOTE inside each fold via pipeline) ───────────────
    print("\n[4/4]  Running 5-fold stratified CV …")
    pipeline = ImbPipeline([
        ('smote', SMOTE(random_state=42)),
        ('rf',    RandomForestClassifier(
                      n_estimators=100,
                      max_depth=8,
                      min_samples_leaf=5,
                      max_features='sqrt',
                      random_state=42,
                      n_jobs=-1,
                  )),
    ])

    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)

    # ── Results ───────────────────────────────────────────────────────────────
    print()
    print("=" * 56)
    print("  RESULTS")
    print("=" * 56)
    print(f"  Test AUC (held-out 20 %)  : {test_auc:.4f}")
    print(f"  5-fold CV AUC (mean ± SD) : {cv_aucs.mean():.4f} ± {cv_aucs.std():.4f}")
    print(f"  CV fold AUCs              : "
          + "  ".join(f"{a:.4f}" for a in cv_aucs))
    print("=" * 56)

    # Feature importances
    print("\n  Feature importances (RF, Gini):")
    imp = sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: -x[1])
    for feat, score in imp:
        bar = "█" * int(score * 80)
        print(f"    {feat:<25} {score:.4f}  {bar}")
    print()


if __name__ == "__main__":
    main()
