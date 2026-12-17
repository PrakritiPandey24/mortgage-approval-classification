"""01_data_cleaning.py

Reconstructed data extraction, cleaning, domain outlier screening, and HMDA
missingness audit module following Chapters 1-2 of the IT 462 EDA Report
(Group B14, 2024 FFIEC HMDA Massachusetts Home-Purchase Applications).
"""

from pathlib import Path
import numpy as np
import pandas as pd


TARGET_AGE_GROUPS = ("25-34", "35-44", "45-54")
APPROVAL_ACTION_CODES = ("1", "2", "3")


def load_and_filter_hmda(csv_path: Path) -> pd.DataFrame:
    """Load 2024 HMDA LAR CSV preserving explicit string markers ('', 'NA', 'Exempt')."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    mask = (
        (df["state_code"] == "MA")
        & (df["loan_purpose"] == "1")
        & (df["applicant_age"].isin(TARGET_AGE_GROUPS))
    )
    filtered = df.loc[mask].copy()
    return filtered.drop_duplicates().reset_index(drop=True)


def to_numeric_hmda(series: pd.Series) -> pd.Series:
    """Convert HMDA string column to float, coercing 'NA', 'Exempt', and blanks to NaN."""
    cleaned = series.replace({"": np.nan, "NA": np.nan, "Exempt": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def apply_domain_and_quality_screening(df: pd.DataFrame) -> pd.DataFrame:
    """Apply project-specific domain thresholds and HMDA FIG quality exclusions."""
    income_num = to_numeric_hmda(df["income"])
    cltv_num = to_numeric_hmda(df["loan_to_value_ratio"])
    loan_term_num = to_numeric_hmda(df["loan_term"])
    loan_amount_num = to_numeric_hmda(df["loan_amount"])

    # Domain screening rules (Section 2.1.1)
    domain_flag = (
        (income_num < 0)
        | (cltv_num > 200.0)
        | (loan_term_num > 600.0)
    )

    # Conservative quality-review exclusions aligned with HMDA FIG Q606 / Q627 (Section 2.1.4)
    q606_flag = (income_num >= 250_000) & (df["property_value"].isin(["NA", "Exempt", ""]))
    q627_flag = (
        (loan_amount_num > 10_000_000)
        & (df["total_units"] == "50-99")
        & (df["action_taken"] == "4")
    )

    keep_mask = ~(domain_flag | q606_flag | q627_flag)
    return df.loc[keep_mask].copy().reset_index(drop=True)


def audit_hmda_missingness(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Quantify Blank, NA, and Exempt counts across core candidate predictors."""
    rows = []
    n_total = len(df)
    for col in columns:
        s = df[col]
        exempt_n = int((s == "Exempt").sum())
        na_n = int((s == "NA").sum())
        blank_n = int((s == "").sum())
        unobs = exempt_n + na_n + blank_n
        rows.append(
            {
                "variable": col,
                "total_unobserved": unobs,
                "unobserved_pct": round(100.0 * unobs / n_total, 2),
                "exempt": exempt_n,
                "na": na_n,
                "blank": blank_n,
            }
        )
    return pd.DataFrame(rows).sort_values("total_unobserved", ascending=False)


def build_approval_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict to action_taken in {1, 2, 3} and construct binary approval target."""
    cohort = df[df["action_taken"].isin(APPROVAL_ACTION_CODES)].copy()
    cohort["approval_binary"] = cohort["action_taken"].isin(["1", "2"]).astype(int)
    return cohort.reset_index(drop=True)


def main(raw_csv: str = "data/2024_hmda_ma_raw.csv", out_csv: str = "data/cleaned_approval_cohort.csv") -> None:
    raw_path = Path(raw_csv)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw HMDA file not found at {raw_path}. Download 2024 MA LAR data from https://ffiec.cfpb.gov/data-publication/2024."
        )

    df_filtered = load_and_filter_hmda(raw_path)
    df_clean = apply_domain_and_quality_screening(df_filtered)
    df_approval = build_approval_cohort(df_clean)

    audit_cols = [
        "debt_to_income_ratio",
        "loan_to_value_ratio",
        "property_value",
        "loan_term",
        "income",
        "conforming_loan_limit",
        "loan_amount",
    ]
    print(audit_hmda_missingness(df_approval, audit_cols).to_string(index=False))

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_approval.to_csv(out_path, index=False)
    print(f"Saved analytical cohort ({len(df_approval):,} rows) to {out_path}")


if __name__ == "__main__":
    main()
