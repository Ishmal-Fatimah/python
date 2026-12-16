import pandas as pd
import pytest

from data.generate_data import generate_customers
from src.churnlab.validation import validate_customer_csv


def test_upload_validation_accepts_generated_customer_data():
    frame = generate_customers(25).drop(columns=["churn"])
    cleaned, warnings = validate_customer_csv(frame)
    assert len(cleaned) == 25
    assert warnings == []


def test_upload_validation_rejects_unrelated_csv():
    with pytest.raises(ValueError, match="not a customer-churn dataset"):
        validate_customer_csv(pd.DataFrame({"student_name": ["A"]}))


def test_upload_validation_rejects_bad_numeric_values():
    frame = generate_customers(5).drop(columns=["churn"])
    frame.loc[0, "monthly_charges"] = "not-a-number"
    with pytest.raises(ValueError, match="non-numeric"):
        validate_customer_csv(frame)


def test_upload_validation_rejects_invalid_binary_values():
    frame = generate_customers(5).drop(columns=["churn"])
    frame.loc[0, "paperless_billing"] = 3
    with pytest.raises(ValueError, match="only 0 or 1"):
        validate_customer_csv(frame)


def test_upload_validation_warns_about_new_categories():
    frame = generate_customers(5).drop(columns=["churn"])
    frame.loc[0, "contract_type"] = "Flexible"
    _, warnings = validate_customer_csv(frame)
    assert any("Unseen contract_type" in warning for warning in warnings)
