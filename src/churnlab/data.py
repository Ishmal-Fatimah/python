import pandas as pd
from .config import FEATURE_COLUMNS, TARGET


def load_dataset(path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + [TARGET])
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Dataset contains no rows.")
    if frame[TARGET].isna().any() or not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must contain non-missing binary labels 0 and 1.")
    return frame
