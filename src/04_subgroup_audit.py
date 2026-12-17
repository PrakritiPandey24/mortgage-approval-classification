"""04_subgroup_audit.py

Reconstructed subgroup selection-rate, Adverse Impact Ratio (AIR), and demographic
sensitivity audit corresponding to Section 5.4 of the IT 462 EDA Report.
"""

import importlib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

fe = importlib.import_module("02_feature_engineering")


DEMOGRAPHIC_DIMENSIONS = {
    "derived_race": "White",
    "derived_ethnicity": "Not Hispanic or Latino",
    "derived_sex": "Male",
    "applicant_age": "25-34",
}


def compute_subgroup_air(
    df_eval: pd.DataFrame, group_col: str, ref_group: str, min_count: int = 10
) -> pd.DataFrame:
    """Compute observed approval rate, model selection rate, and Adverse Impact Ratio (AIR)."""
    grouped = (
        df_eval.groupby(group_col)
        .agg(
            n=("y_pred", "size"),
            observed_approval=("y_true", "mean"),
            model_selection=("y_pred", "mean"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["n"] >= min_count].copy()
    ref_rate = float(grouped.loc[grouped[group_col] == ref_group, "model_selection"].iloc[0])
    grouped["AIR"] = (grouped["model_selection"] / ref_rate).round(4)
    grouped["observed_approval_pct"] = (100.0 * grouped["observed_approval"]).round(2)
    grouped["model_selection_pct"] = (100.0 * grouped["model_selection"]).round(2)
    return grouped[[group_col, "n", "observed_approval_pct", "model_selection_pct", "AIR"]]


def run_subgroup_and_sensitivity_audit(cleaned_csv: str = "data/cleaned_approval_cohort.csv") -> None:
    df = pd.read_csv(cleaned_csv, dtype=str, keep_default_na=False)
    y = df["approval_binary"].astype(int)

    df_train, df_test, y_train, y_test = train_test_split(
        df, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_test = fe.fit_transform_features(df_train, df_test)

    rf_params = dict(n_estimators=150, max_depth=14, min_samples_split=10, min_samples_leaf=4, random_state=42, n_jobs=-1)
    rf_full = RandomForestClassifier(**rf_params).fit(X_train, y_train)
    y_pred_full = rf_full.predict(X_test)
    y_prob_full = rf_full.predict_proba(X_test)[:, 1]

    eval_df = df_test[list(DEMOGRAPHIC_DIMENSIONS.keys())].copy()
    eval_df["y_true"] = y_test.values
    eval_df["y_pred"] = y_pred_full

    for dim, ref in DEMOGRAPHIC_DIMENSIONS.items():
        print(f"\n--- Subgroup Audit: {dim} (ref: {ref}) ---")
        print(compute_subgroup_air(eval_df, dim, ref).to_string(index=False))

    # Sensitivity model excluding direct demographic predictors
    demo_prefixes = tuple(f"{d}__" for d in DEMOGRAPHIC_DIMENSIONS.keys())
    non_demo_cols = [c for c in X_train.columns if not c.startswith(demo_prefixes)]
    rf_nodemo = RandomForestClassifier(**rf_params).fit(X_train[non_demo_cols], y_train)
    y_pred_nodemo = rf_nodemo.predict(X_test[non_demo_cols])
    y_prob_nodemo = rf_nodemo.predict_proba(X_test[non_demo_cols])[:, 1]

    print("\n--- Sensitivity Comparison (Table 5.5) ---")
    print(
        pd.DataFrame(
            [
                {
                    "model": "Full Random Forest research model",
                    "accuracy_pct": round(100.0 * accuracy_score(y_test, y_pred_full), 2),
                    "roc_auc": round(roc_auc_score(y_test, y_prob_full), 4),
                    "denial_recall_pct": round(100.0 * recall_score(1 - y_test, 1 - y_pred_full), 2),
                },
                {
                    "model": "RF excluding direct demographic predictors",
                    "accuracy_pct": round(100.0 * accuracy_score(y_test, y_pred_nodemo), 2),
                    "roc_auc": round(roc_auc_score(y_test, y_prob_nodemo), 4),
                    "denial_recall_pct": round(100.0 * recall_score(1 - y_test, 1 - y_pred_nodemo), 2),
                },
            ]
        ).to_string(index=False)
    )


if __name__ == "__main__":
    run_subgroup_and_sensitivity_audit()
