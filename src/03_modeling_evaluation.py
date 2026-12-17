"""03_modeling_evaluation.py

Reconstructed training and evaluation pipeline for the 6 classification configurations
and Logistic Regression HC3 odds ratios documented in Chapter 5 of the IT 462 EDA Report.
"""

import importlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

fe = importlib.import_module("02_feature_engineering")


def evaluate_classifier(name: str, y_true: pd.Series, y_pred: np.ndarray, y_prob_approved: np.ndarray) -> dict:
    """Compute overall and minority-denial metrics (denial class y=0 treated as positive for denial metrics)."""
    y_denial_true = 1 - y_true
    y_denial_pred = 1 - y_pred
    y_denial_prob = 1.0 - y_prob_approved

    return {
        "model": name,
        "accuracy_pct": round(100.0 * accuracy_score(y_true, y_pred), 2),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "denial_precision": round(precision_score(y_denial_true, y_denial_pred, zero_division=0), 4),
        "denial_recall": round(recall_score(y_denial_true, y_denial_pred, zero_division=0), 4),
        "denial_f1": round(f1_score(y_denial_true, y_denial_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob_approved), 4),
        "denial_pr_auc": round(average_precision_score(y_denial_true, y_denial_prob), 4),
    }


def fit_logistic_odds_ratios(X_train_scaled: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Estimate maximum-likelihood logit odds ratios with HC3 robust standard errors."""
    X_const = sm.add_constant(X_train_scaled, has_constant="add")
    logit = sm.Logit(y_train, X_const).fit(cov_type="HC3", disp=False)
    conf = logit.conf_int()
    return pd.DataFrame(
        {
            "predictor": X_const.columns,
            "odds_ratio": np.exp(logit.params).round(4),
            "ci_low": np.exp(conf[0]).round(4),
            "ci_high": np.exp(conf[1]).round(4),
            "p_value": logit.pvalues.round(4),
        }
    )


def run_benchmark(cleaned_csv: str = "data/cleaned_approval_cohort.csv") -> pd.DataFrame:
    df = pd.read_csv(cleaned_csv, dtype=str, keep_default_na=False)
    y = df["approval_binary"].astype(int)

    df_train, df_test, y_train, y_test = train_test_split(
        df, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_test = fe.fit_transform_features(df_train, df_test)

    # Standardize numerical predictors strictly for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

    results = []

    # 1-2. Logistic Regression (Default & Class-Weighted)
    for label, cw in [("Logistic Regression (default)", None), ("Logistic Regression (weighted)", "balanced")]:
        lr = LogisticRegression(max_iter=1000, class_weight=cw, random_state=42)
        lr.fit(X_train_scaled, y_train)
        results.append(evaluate_classifier(label, y_test, lr.predict(X_test_scaled), lr.predict_proba(X_test_scaled)[:, 1]))

    # 3-4. Random Forest (Default & Class-Weighted)
    rf_params = dict(n_estimators=150, max_depth=14, min_samples_split=10, min_samples_leaf=4, random_state=42, n_jobs=-1)
    for label, cw in [("Random Forest (default)", None), ("Random Forest (weighted)", "balanced")]:
        rf = RandomForestClassifier(**rf_params, class_weight=cw)
        rf.fit(X_train, y_train)
        results.append(evaluate_classifier(label, y_test, rf.predict(X_test), rf.predict_proba(X_test)[:, 1]))

    # 5. SMOTE + Random Forest (SMOTE applied strictly to training fold)
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    rf_smote = RandomForestClassifier(**rf_params)
    rf_smote.fit(X_train_res, y_train_res)
    results.append(
        evaluate_classifier("SMOTE + Random Forest", y_test, rf_smote.predict(X_test), rf_smote.predict_proba(X_test)[:, 1])
    )

    # 6. XGBoost
    xgb = XGBClassifier(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    results.append(evaluate_classifier("XGBoost", y_test, xgb.predict(X_test), xgb.predict_proba(X_test)[:, 1]))

    summary = pd.DataFrame(results)
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    run_benchmark()
