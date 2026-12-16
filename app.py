import json
import pandas as pd
import streamlit as st

from src.churnlab.config import DATA_PATH, FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH
from src.churnlab.predict import score_customers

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
st.write("Upload a CSV with the feature columns below. A churn target column is not needed.")
st.code(", ".join(FEATURE_COLUMNS))
uploaded = st.file_uploader("Choose CSV", type=["csv"])
if uploaded:
    try:
        incoming = pd.read_csv(uploaded)
        missing = sorted(set(FEATURE_COLUMNS).difference(incoming.columns))
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            scored = score_customers(incoming)
            st.success(f"Scored {len(scored):,} records.")
            st.metric("High-risk records", int((scored["risk_segment"] == "High").sum()))
            st.dataframe(scored.sort_values("churn_probability", ascending=False), use_container_width=True)
            st.download_button(
                "Download predictions", scored.to_csv(index=False).encode("utf-8"),
                "customer_churn_predictions.csv", "text/csv"
            )
    except Exception as error:
        st.error(f"Unable to score file: {error}")

st.info(
    "This portfolio demo uses synthetic data. Scores are probabilistic signals, not facts "
    "about individuals. Validate privacy, fairness, calibration and business impact before deployment."
)
