"""Validation helpers for customer churn scoring uploads."""
import numpy as np
import pandas as pd

from .config import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

MAX_UPLOAD_ROWS = 100_000
BINARY_FEATURES = ["paperless_billing", "senior_citizen"]
ALLOWED_CATEGORIES = {
    "contract_type": {"Month-to-month", "One year", "Two year"},
    "internet_service": {"Fiber", "DSL", "No"},
    "payment_method": {
        "Electronic check", "Mailed check", "Bank transfer", "Credit card"
    },
}


def validate_customer_csv(frame: pd.DataFrame):
    """Return a cleaned copy and non-blocking warnings for a scoring CSV."""
    if frame.empty:
        raise ValueError("The CSV has a header but contains no customer rows.")
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found: {duplicates}")

    missing = sorted(set(FEATURE_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(
            "This file is not a customer-churn dataset. Missing required columns: "
            + ", ".join(missing)
        )
    if len(frame) > MAX_UPLOAD_ROWS:
        raise ValueError(
            f"The file has {len(frame):,} rows. The upload limit is "
            f"{MAX_UPLOAD_ROWS:,} rows."
        )

    cleaned = frame.copy()
    for column in NUMERIC_FEATURES:
        converted = pd.to_numeric(cleaned[column], errors="coerce")
        invalid = converted.isna()
        if invalid.any():
            raise ValueError(
                f"Column '{column}' contains {int(invalid.sum())} blank or "
                "non-numeric value(s). Please correct them and upload again."
            )
        if not np.isfinite(converted.to_numpy(dtype=float)).all():
            raise ValueError(f"Column '{column}' contains infinite values.")
        if (converted < 0).any():
            raise ValueError(f"Column '{column}' cannot contain negative values.")
        cleaned[column] = converted

    for column in BINARY_FEATURES:
        if not cleaned[column].isin([0, 1]).all():
            raise ValueError(
                f"Column '{column}' must contain only 0 or 1. "
                "Use 1 for Yes/true and 0 for No/false."
            )
        cleaned[column] = cleaned[column].astype(int)

    warnings = []
    for column in CATEGORICAL_FEATURES:
        if cleaned[column].isna().any():
            raise ValueError(f"Column '{column}' contains blank values.")
        cleaned[column] = cleaned[column].astype(str).str.strip()
        if (cleaned[column] == "").any():
            raise ValueError(f"Column '{column}' contains blank values.")
        unknown = sorted(set(cleaned[column]) - ALLOWED_CATEGORIES[column])
        if unknown:
            warnings.append(
                f"Unseen {column} value(s): {', '.join(unknown)}. "
                "The model can process them, but predictions may be less reliable."
            )

    return cleaned, warnings
