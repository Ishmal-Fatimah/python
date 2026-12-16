from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "customers.csv"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
REPORT_DIR = ROOT_DIR / "reports"
MODEL_PATH = ARTIFACT_DIR / "churn_model.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
PREDICTIONS_PATH = REPORT_DIR / "test_predictions.csv"

TARGET = "churn"
NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges", "total_charges",
    "support_tickets", "paperless_billing", "senior_citizen",
]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "payment_method"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
