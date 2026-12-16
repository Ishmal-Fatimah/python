import json
import pandas as pd
import streamlit as st

from src.churnlab.config import DATA_PATH, FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH
from src.churnlab.predict import score_customers
from src.churnlab.validation import validate_customer_csv

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📊", layout="wide")
st.title("Customer Churn Intelligence")
st.caption("Explore churn patterns and score customer records for retention analysis.")

if not DATA_PATH.exists():
    st.warning("Demo dataset missing. Run: python data/generate_data.py")
    st.stop()
if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.warning("Model missing. Run: python -m src.churnlab.train")
    st.stop()

data = pd.read_csv(DATA_PATH)
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
test = metrics["test_metrics"]

a, b, c, d = st.columns(4)
a.metric("Demo customers", f"{len(data):,}")
b.metric("Synthetic churn rate", f"{data['churn'].mean():.1%}")
c.metric("Test recall", f"{test['recall']:.1%}")
d.metric("Test ROC-AUC", f"{test['roc_auc']:.3f}")

left, right = st.columns(2)
with left:
    st.subheader("Churn rate by contract")
    st.bar_chart(data.groupby("contract_type", observed=True)["churn"].mean())
with right:
    st.subheader("Churn rate by tenure")
    st.line_chart(data.groupby("tenure_months")["churn"].mean())

st.subheader("Candidate model comparison")
st.bar_chart(pd.DataFrame.from_dict(
    metrics["model_comparison_roc_auc"], orient="index", columns=["ROC-AUC"]
))
st.caption(f"Selected model: {metrics['selected_model']}")

st.divider()
st.subheader("Score a customer CSV")
st.write(
    "Upload customer subscription data to estimate churn probability. "
    "This model is specialised for customer churn; unrelated datasets such as "
    "student, sales or hospital records are not supported."
)
st.caption("Required feature columns (extra columns such as customer_id are allowed):")
st.code(", ".join(FEATURE_COLUMNS))

template = pd.DataFrame({
    "tenure_months": [12],
    "monthly_charges": [75.5],
    "total_charges": [906.0],
    "support_tickets": [3],
    "paperless_billing": [1],
    "senior_citizen": [0],
    "contract_type": ["Month-to-month"],
    "internet_service": ["Fiber"],
    "payment_method": ["Electronic check"],
})
st.download_button(
    "Download sample CSV template",
    template.to_csv(index=False).encode("utf-8"),
    "customer_churn_upload_template.csv",
    "text/csv",
)
uploaded = st.file_uploader("Choose your customer CSV", type=["csv"])

if uploaded:
    try:
        incoming = pd.read_csv(uploaded)
        cleaned, warnings = validate_customer_csv(incoming)
        st.success(
            f"CSV validated successfully: {len(cleaned):,} customer records "
            f"and {len(incoming.columns):,} columns."
        )
        for warning in warnings:
            st.warning(warning)
        with st.expander("Preview uploaded data", expanded=False):
            st.dataframe(cleaned.head(10), use_container_width=True)

        scored = score_customers(cleaned)
        high_risk = int((scored["risk_segment"] == "High").sum())
        medium_risk = int((scored["risk_segment"] == "Medium").sum())
        low_risk = int((scored["risk_segment"] == "Low").sum())
        st.subheader("Prediction summary")
        x, y, z = st.columns(3)
        x.metric("High risk", f"{high_risk:,}")
        y.metric("Medium risk", f"{medium_risk:,}")
        z.metric("Low risk", f"{low_risk:,}")
        st.dataframe(
            scored.sort_values("churn_probability", ascending=False),
            use_container_width=True,
        )
        st.download_button(
            "Download predictions",
            scored.to_csv(index=False).encode("utf-8"),
            "customer_churn_predictions.csv",
            "text/csv",
        )
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not read this CSV. Check its format and encoding. Details: {error}")
    except ValueError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Unable to score file: {error}")

st.info(
    "This portfolio demo uses synthetic data. Scores are probabilistic signals, not facts "
    "about individuals. Validate privacy, fairness, calibration and business impact before deployment."
)
