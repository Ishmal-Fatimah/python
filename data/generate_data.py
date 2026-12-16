from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.churnlab.config import DATA_PATH


def generate_customers(n_rows: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate reproducible synthetic subscription data."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n_rows)
    monthly = np.clip(rng.normal(70, 22, n_rows), 18, 125).round(2)
    contracts = rng.choice(["Month-to-month", "One year", "Two year"], n_rows, p=[.56, .25, .19])
    internet = rng.choice(["Fiber", "DSL", "No"], n_rows, p=[.48, .37, .15])
    tickets = np.clip(rng.poisson(1.3, n_rows), 0, 10)
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n_rows, p=[.36, .16, .25, .23]
    )
    paperless = rng.binomial(1, .62, n_rows)
    senior = rng.binomial(1, .18, n_rows)
    total = (monthly * tenure * rng.normal(.96, .06, n_rows)).clip(0).round(2)

    log_odds = (
        1.15 - .045 * tenure + .025 * (monthly - 70) + .30 * tickets
        + .85 * (contracts == "Month-to-month")
        - .65 * (contracts == "Two year")
        + .30 * (internet == "Fiber")
        + .28 * (payment == "Electronic check") + .18 * senior
    )
    probability = 1 / (1 + np.exp(-log_odds))
    churn = rng.binomial(1, probability)

    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n_rows + 1)],
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": total,
        "contract_type": contracts,
        "internet_service": internet,
        "support_tickets": tickets,
        "payment_method": payment,
        "paperless_billing": paperless,
        "senior_citizen": senior,
        "churn": churn,
    })


def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_customers()
    frame.to_csv(DATA_PATH, index=False)
    print(f"Generated {len(frame):,} synthetic records: {DATA_PATH}")
    print(f"Synthetic churn rate: {frame['churn'].mean():.1%}")


if __name__ == "__main__":
    main()
