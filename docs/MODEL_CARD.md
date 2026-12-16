# Model Card: Customer Churn Intelligence

## Purpose
Educational demonstration of a binary classification workflow for synthetic subscription churn.

## Intended users
Students, reviewers and data science learners assessing an end-to-end tabular machine learning project.

## Data
Generated locally by data/generate_data.py with a fixed random seed. All records are synthetic; no real person or company data is included.

## Model
The training workflow compares Logistic Regression and Random Forest pipelines. The candidate with the higher ROC-AUC on a stratified held-out test split is saved.

## Evaluation
Accuracy, precision, recall, F1-score, ROC-AUC, classification report, confusion matrix and ROC curve are produced. Since the data is synthetic, metrics only demonstrate code execution and learning of simulated patterns.

## Limitations
- Synthetic patterns do not represent validated customer behaviour.
- A random split does not measure future-period generalisation.
- The default probability threshold is 0.50.
- Demographic features require careful fairness review.

## Before real-world use
Use authorised representative data, define the decision context, assess privacy and subgroup performance, evaluate calibration on later-period data, monitor drift, and retain human oversight for consequential decisions.
