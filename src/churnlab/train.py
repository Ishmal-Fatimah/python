import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    ConfusionMatrixDisplay, RocCurveDisplay, classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import (
    DATA_PATH, ARTIFACT_DIR, REPORT_DIR, MODEL_PATH, METRICS_PATH,
    PREDICTIONS_PATH, FEATURE_COLUMNS, TARGET,
)
from .data import load_dataset
from .features import build_preprocessor


def save_feature_importance(model, x_test, y_test):
    """Save permutation feature importance for the selected fitted model."""
    result = permutation_importance(
        model,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    importance = pd.DataFrame({
        "feature": x_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    importance.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        importance["feature"],
        importance["importance_mean"],
        xerr=importance["importance_std"],
        capsize=3,
    )
    ax.set_xlabel("Mean decrease in ROC-AUC")
    ax.set_title("Permutation Feature Importance")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return importance


def train(data_path=DATA_PATH):
    frame = load_dataset(data_path)
    x, y = frame[FEATURE_COLUMNS], frame[TARGET]
    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("Training requires at least two records in each class.")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=.2, random_state=42, stratify=y
    )
    candidates = {
        "Logistic Regression": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3,
                class_weight="balanced", random_state=42, n_jobs=-1
            )),
        ]),
    }

    fitted, comparison = {}, {}
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        score = model.predict_proba(x_test)[:, 1]
        comparison[name] = float(roc_auc_score(y_test, score))
        fitted[name] = model

    selected = max(comparison, key=comparison.get)
    model = fitted[selected]
    predicted = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1]
    metrics = {
        "selected_model": selected,
        "model_comparison_roc_auc": comparison,
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "precision": float(precision_score(y_test, predicted, zero_division=0)),
            "recall": float(recall_score(y_test, predicted, zero_division=0)),
            "f1_score": float(f1_score(y_test, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probability)),
        },
        "classification_report": classification_report(
            y_test, predicted, output_dict=True, zero_division=0
        ),
        "test_rows": int(len(y_test)),
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    output = x_test.copy()
    output.insert(0, "customer_id", frame.loc[x_test.index, "customer_id"].values)
    output["actual_churn"] = y_test.values
    output["predicted_churn"] = predicted
    output["churn_probability"] = probability.round(4)
    output.to_csv(PREDICTIONS_PATH, index=False)

    save_feature_importance(model, x_test, y_test)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, predicted, ax=axes[0], colorbar=False)
    RocCurveDisplay.from_predictions(y_test, probability, ax=axes[1])
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "model_evaluation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Selected model: {selected}")
    print(json.dumps(metrics["test_metrics"], indent=2))
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Feature importance saved to: {REPORT_DIR / 'feature_importance.csv'}")
    return metrics


if __name__ == "__main__":
    train()
