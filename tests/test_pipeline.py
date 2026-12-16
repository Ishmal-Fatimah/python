import pandas as pd
import pytest

from data.generate_data import generate_customers
from src.churnlab.config import FEATURE_COLUMNS, TARGET
from src.churnlab.data import load_dataset
from src.churnlab.features import build_preprocessor


def test_generator_is_reproducible():
    pd.testing.assert_frame_equal(
        generate_customers(100, 7), generate_customers(100, 7)
    )


def test_generated_schema_and_labels():
    frame = generate_customers(200)
    assert set(FEATURE_COLUMNS + [TARGET]).issubset(frame.columns)
    assert set(frame[TARGET].unique()).issubset({0, 1})
    assert len(frame) == 200


def test_loader_rejects_missing_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"churn": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_preprocessor_transforms_data():
    frame = generate_customers(120)
    result = build_preprocessor().fit_transform(frame[FEATURE_COLUMNS])
    assert result.shape[0] == len(frame)
    assert result.shape[1] > len(FEATURE_COLUMNS)
