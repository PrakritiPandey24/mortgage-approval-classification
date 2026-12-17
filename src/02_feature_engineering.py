"""02_feature_engineering.py

Reconstructed feature engineering, DTI encoding, log transformation, target-leakage
audit, VIF multicollinearity screening, and feature ranking (RF MDI & Mutual Info)
matching Chapter 4 of the IT 462 EDA Report.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor


# Post-decision pricing, borrowing-cost, denial-reason, and lender ID exclusions (Table 4.5)
LEAKAGE_COLUMNS = [
    "action_taken",
    "purchaser_type",
    "total_loan_costs",
    "origination_charges",
    "discount_points",
    "interest_rate",
    "rate_spread",
    "hoepa_status",
    "prepayment_penalty_term",
    "intro_rate_period",
    "initially_payable_to_institution",
    "lei",
    "denial_reason-1",
    "denial_reason-2",
    "denial_reason-3",
    "denial_reason-4",
]

# Reference categories dropped during One-Hot Encoding (Table 4.3 / 4.8)
OHE_REFERENCE_CATEGORIES = {
    "derived_loan_product_type": "Conventional:First Lien",
    "lien_status": "1",
    "applicant_credit_score_type": "1",
    "derived_race": "White",
    "derived_ethnicity": "Not Hispanic or Latino",
    "derived_sex": "Male",
    "applicant_age": "25-34",
    "occupancy_type": "1",
    "conforming_loan_limit_clean": "C",
}

DTI_INTERVAL_MAP = {
    "<20%": 15.0,
    "20%-<30%": 25.0,
    "30%-<36%": 33.0,
    "50%-60%": 55.0,
    ">60%": 65.0,
}


def to_numeric_clean(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"": np.nan, "NA": np.nan, "Exempt": np.nan}), errors="coerce")


def engineer_dti_features(raw_dti: pd.Series, fill_median: float) -> pd.DataFrame:
    """Create 5 disciplined DTI features from 21 raw HMDA reporting brackets."""
    s = raw_dti.replace({"": "Not Reported"}).astype(str)
    mapped = s.replace(DTI_INTERVAL_MAP)
    numeric = pd.to_numeric(mapped, errors="coerce")

    return pd.DataFrame(
        {
            "dti_numeric": numeric.fillna(fill_median),
            "dti_gt_60": (numeric > 60.0).astype(int),
            "dti_50_60": ((numeric >= 50.0) & (numeric <= 60.0)).astype(int),
            "dti_exempt": (s == "Exempt").astype(int),
            "dti_not_applicable": (s == "Not Applicable").astype(int),
        },
        index=raw_dti.index,
    )


def fit_transform_features(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """Fit imputers, log transforms, and reference-coded OHE strictly on training data."""
    num_cols = ["income", "property_value", "loan_to_value_ratio", "loan_term", "loan_amount"]
    train_num = {c: to_numeric_clean(df_train[c]) for c in num_cols}
    test_num = {c: to_numeric_clean(df_test[c]) for c in num_cols}

    medians = {c: float(train_num[c].median()) for c in num_cols}

    # Fit DTI median on valid numeric/interval training rows
    dti_train_raw = pd.to_numeric(
        df_train["debt_to_income_ratio"].replace(DTI_INTERVAL_MAP), errors="coerce"
    )
    dti_median = float(dti_train_raw.median())

    def build_matrix(df: pd.DataFrame, parsed_num: dict[str, pd.Series]) -> pd.DataFrame:
        out = engineer_dti_features(df["debt_to_income_ratio"], fill_median=dti_median)
        out["income_log"] = np.log1p(parsed_num["income"].fillna(medians["income"]).clip(lower=0))
        out["loan_amount_log"] = np.log1p(parsed_num["loan_amount"].fillna(medians["loan_amount"]).clip(lower=0))
        out["property_value_log"] = np.log1p(parsed_num["property_value"].fillna(medians["property_value"]).clip(lower=0))
        out["loan_to_value_ratio_imputed"] = parsed_num["loan_to_value_ratio"].fillna(medians["loan_to_value_ratio"])
        out["loan_term_imputed"] = parsed_num["loan_term"].fillna(medians["loan_term"])

        for ctx_col in [
            "tract_minority_population_percent",
            "tract_to_msa_income_percentage",
            "tract_population",
            "ffiec_msa_md_median_family_income",
        ]:
            out[ctx_col] = to_numeric_clean(df[ctx_col]).fillna(0.0)
        return out

    X_train_num = build_matrix(df_train, train_num)
    X_test_num = build_matrix(df_test, test_num)

    # Prepare clean conforming loan limit label
    for frame in (df_train, df_test):
        frame["conforming_loan_limit_clean"] = frame["conforming_loan_limit"].replace({"": "Not Reported"})

    # Reference-coded OHE fitted on training categories
    ohe_train_parts, ohe_test_parts = [], []
    for col, ref_val in OHE_REFERENCE_CATEGORIES.items():
        cats = sorted(c for c in df_train[col].dropna().unique() if c != ref_val)
        for cat in cats:
            dummy_name = f"{col}__{cat}"
            ohe_train_parts.append((df_train[col] == cat).astype(int).rename(dummy_name))
            ohe_test_parts.append((df_test[col] == cat).astype(int).rename(dummy_name))

    X_train = pd.concat([X_train_num] + ohe_train_parts, axis=1)
    X_test = pd.concat([X_test_num] + ohe_test_parts, axis=1)
    return X_train, X_test


def compute_vif_table(X_continuous: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) and Tolerance across continuous predictors."""
    arr = X_continuous.astype(float).values
    records = []
    for idx, col in enumerate(X_continuous.columns):
        vif_val = variance_inflation_factor(arr, idx)
        records.append({"feature": col, "vif": round(vif_val, 2), "tolerance": round(1.0 / vif_val, 3)})
    return pd.DataFrame(records).sort_values("vif", ascending=False)


def rank_features(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exploratory Random Forest MDI and Mutual Information rankings on training split."""
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=15, class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_df = pd.DataFrame({"feature": X_train.columns, "mdi": rf.feature_importances_}).sort_values(
        "mdi", ascending=False
    )

    mi_scores = mutual_info_classif(X_train, y_train, n_neighbors=5, random_state=42)
    mi_df = pd.DataFrame({"feature": X_train.columns, "mi_nats": mi_scores}).sort_values(
        "mi_nats", ascending=False
    )
    return rf_df, mi_df


if __name__ == "__main__":
    df = pd.read_csv("data/cleaned_approval_cohort.csv", dtype=str, keep_default_na=False)
    y = df["approval_binary"].astype(int)
    df_train, df_test, y_train, y_test = train_test_split(df, y, test_size=0.20, stratify=y, random_state=42)
    X_train, X_test = fit_transform_features(df_train, df_test)
    print(f"Encoded design matrix shape: train={X_train.shape}, test={X_test.shape}")
