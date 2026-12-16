import joblib
import pandas as pd
from .config import FEATURE_COLUMNS, MODEL_PATH


def score_customers(frame: pd.DataFrame, model_path=MODEL_PATH) -> pd.DataFrame:
    missing = sorted(set(FEATURE_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Input is missing feature columns: {missing}")
    model = joblib.load(model_path)
    result = frame.copy()
    result["churn_probability"] = model.predict_proba(frame[FEATURE_COLUMNS])[:, 1]
    result["predicted_churn"] = (result["churn_probability"] >= .5).astype(int)
    result["risk_segment"] = pd.cut(
        result["churn_probability"], [-.001, .30, .60, 1.0],
        labels=["Low", "Medium", "High"], include_lowest=True
    ).astype(str)
    return result
