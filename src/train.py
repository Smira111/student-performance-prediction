"""
Model Training: Baseline + XGBoost with Optuna Tuning + Calibration
Saves final model to models/
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import joblib
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    f1_score, roc_auc_score, brier_score_loss,
    classification_report, confusion_matrix
)
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from xgboost import XGBClassifier
from pipeline import preprocessor, FEATURE_COLS

# ── Load data ───────────────────────────────────────────────────────────────
BASE = os.path.join(os.path.dirname(__file__), "..")
df = pd.read_csv(os.path.join(BASE, "data", "students.csv"))
X = df[FEATURE_COLS]
y = df["passed"]

Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ── Baselines ────────────────────────────────────────────────────────────────
print("=" * 55)
print("  BASELINE MODELS — 5-Fold Stratified CV")
print("=" * 55)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
baselines = {
    "LogisticRegression": Pipeline([("pre", preprocessor), ("clf", LogisticRegression(max_iter=500))]),
    "RandomForest":       Pipeline([("pre", preprocessor), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))]),
}
for name, model in baselines.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1")
    print(f"  {name:<22} F1={scores.mean():.4f} ± {scores.std():.4f}")

# ── Optuna XGBoost Tuning ────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  OPTUNA HYPERPARAMETER TUNING (30 trials)")
print("=" * 55)

def objective(trial):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 3, 8),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.0, 5.0),
        reg_alpha=trial.suggest_float("reg_alpha", 0.0, 2.0),
        random_state=42, n_jobs=-1, tree_method="hist", eval_metric="logloss"
    )
    pipe = Pipeline([("pre", preprocessor), ("clf", XGBClassifier(**params))])
    pipe.fit(Xtr, ytr)
    return f1_score(yva, pipe.predict(Xva))

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)
best_params = study.best_params
print(f"  Best F1: {study.best_value:.4f}")
print(f"  Best params: {best_params}")

# ── Final model with calibration ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TRAINING FINAL CALIBRATED MODEL")
print("=" * 55)

final_pipe = Pipeline([
    ("pre", preprocessor),
    ("clf", XGBClassifier(**best_params, random_state=42, n_jobs=-1,
                          tree_method="hist", eval_metric="logloss"))
])
calibrated = CalibratedClassifierCV(final_pipe, method="isotonic", cv=3)
calibrated.fit(Xtr, ytr)

# ── Evaluation ───────────────────────────────────────────────────────────────
proba = calibrated.predict_proba(Xva)[:, 1]
pred  = (proba >= 0.5).astype(int)

print("\n  Classification Report:")
print(classification_report(yva, pred, digits=3))
print(f"  ROC-AUC : {roc_auc_score(yva, proba):.4f}")
print(f"  Brier   : {brier_score_loss(yva, proba):.4f}")

metrics = {
    "roc_auc": round(roc_auc_score(yva, proba), 4),
    "f1":      round(f1_score(yva, pred), 4),
    "brier":   round(brier_score_loss(yva, proba), 4),
    "best_params": best_params
}

# ── Save ─────────────────────────────────────────────────────────────────────
os.makedirs(os.path.join(BASE, "models"), exist_ok=True)
joblib.dump(calibrated, os.path.join(BASE, "models", "student_perf_calibrated.joblib"))
with open(os.path.join(BASE, "models", "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

print("\n  Model saved → models/student_perf_calibrated.joblib")
print("  Metrics saved → models/metrics.json")
