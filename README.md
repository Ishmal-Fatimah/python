# Customer Churn Intelligence

An end-to-end Python data science portfolio project for analysing subscription churn, comparing classification models, and producing customer risk scores.

**Data transparency:** the generator creates synthetic records for demonstration only. No real customer data is included, and the reported scores are not evidence of real-world performance.

## Skills demonstrated
- Data generation, validation and exploratory analysis
- Reproducible preprocessing with scikit-learn pipelines
- Logistic Regression and Random Forest comparison
- Classification metrics, confusion matrix and ROC curve
- Model persistence and batch prediction
- Streamlit dashboard and automated tests
- CSV schema validation, data-quality checks and actionable upload feedback

## Quick start
Requires Python 3.10+.

1. Create and activate an environment:
   - Windows: `py -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
2. Install dependencies: `pip install -r requirements.txt`
3. Generate data: `python data/generate_data.py`
4. Train models: `python -m src.churnlab.train`
5. Launch dashboard: `streamlit run app.py`
6. Run tests: `pytest -q`

## Project layout
- `app.py`: interactive Streamlit dashboard and CSV scoring interface
- `data/generate_data.py`: reproducible synthetic dataset generator
- `src/churnlab/data.py`: training dataset validation
- `src/churnlab/features.py`: preprocessing pipeline
- `src/churnlab/validation.py`: upload schema and data-quality validation
- `src/churnlab/train.py`: model training and evaluation
- `src/churnlab/predict.py`: batch scoring interface
- `tests/`: automated checks
- `docs/MODEL_CARD.md`: intended use and limitations

Training creates `artifacts/churn_model.joblib` and evaluation files under `reports/`. These generated outputs are excluded from Git.

## CSV upload requirements

The dashboard scores **customer churn datasets only**. It is not a universal CSV predictor and cannot make predictions for unrelated student, sales, hospital or other datasets.

Required feature columns:
- Numeric: `tenure_months`, `monthly_charges`, `total_charges`, `support_tickets`, `paperless_billing`, `senior_citizen`
- Categorical: `contract_type`, `internet_service`, `payment_method`

Extra columns (for example, `customer_id`) are retained in the output. A target column named `churn` is not required for uploaded records.

The dashboard provides a downloadable sample CSV template. Upload validation checks missing/duplicate columns, empty files, numeric values, non-negative amounts/counts, binary flags and blank categories. Unseen category labels are accepted with a warning because the trained encoder can handle unknown categories; however, predictions may be less reliable. Uploads are limited to 100,000 rows.

## Input features
Customer tenure, monthly and total charges, contract type, internet service, support tickets, payment method, paperless billing and a synthetic senior-citizen indicator. The training target is churn (1 = churn, 0 = retained).

## Method
A stratified hold-out split is used. Numeric values are imputed and scaled; categorical values are imputed and one-hot encoded. Preprocessing is fitted within each model pipeline to reduce leakage. Logistic Regression and Random Forest are compared using test ROC-AUC. The selected model and evaluation metrics are saved locally.

## Responsible use
Predictions are probabilistic decision-support signals, not facts about individuals. Before any real deployment, use authorised representative data, assess privacy and fairness, evaluate calibration and time-based performance, and monitor drift. Do not make consequential decisions solely from model scores.

## Future work
Time-based validation, probability calibration, SHAP explanations, model tracking and drift monitoring.
