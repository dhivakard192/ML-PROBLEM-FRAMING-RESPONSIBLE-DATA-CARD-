# ==========================================================
# CUSTOMER CHURN PREDICTION USING MACHINE LEARNING
# COMPLETE INTERNSHIP IMPLEMENTATION
# STEP 1, STEP 2, STEP 3 AND STEP 4
# ==========================================================


# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================================
# LOAD DATASET
# ==========================================================

df = pd.read_csv("customer-churn-training.csv")

print("\nCUSTOMER CHURN DATASET")
print("=" * 50)

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())


# ==========================================================
# STEP 1: DATA ANALYSIS AND VISUALIZATION
# ==========================================================

print("\nCHURN DISTRIBUTION")
print(df['churned'].value_counts())

sns.countplot(data=df, x='churned')
plt.title("Customer Churn Distribution")
plt.xlabel("Churned (0 = Stay, 1 = Leave)")
plt.ylabel("Number of Customers")
plt.show()


# ==========================================================
# NON-ML BASELINE: MAJORITY CLASS PREDICTION
# ==========================================================

majority_class = df['churned'].mode()[0]

predictions = np.full(len(df), majority_class)

baseline_accuracy = accuracy_score(
    df['churned'],
    predictions
) * 100

print("\nBASELINE ACCURACY:", baseline_accuracy, "%")


# ==========================================================
# CUSTOMER BEHAVIOUR ANALYSIS
# ==========================================================

print("\nCHURN BASED ON PLAN TYPE")

print(pd.crosstab(
    df['plan_type'],
    df['churned']
))

print("\nAVERAGE MONTHLY SPENDING")

print(df.groupby('churned')
      ['monthly_spend_inr'].mean())

print("\nAVERAGE SUPPORT TICKETS")

print(df.groupby('churned')
      ['support_tickets'].mean())

print("\nAVERAGE LOGIN INACTIVITY")

print(df.groupby('churned')
      ['last_login_days'].mean())


# ==========================================================
# STEP 2: RESPONSIBLE DATA CARD
# ==========================================================

print("\nRESPONSIBLE DATA CARD")
print("=" * 50)

data_card = {
    "Project": "Customer Churn Prediction",
    "Dataset": "customer-churn-training.csv",
    "Total Records": len(df),
    "Total Columns": len(df.columns),
    "Target Variable": "churned",
    "Data Source": "Internship-provided dataset",
    "Consent": "Not specified; verification required",
    "Sensitive Attributes": "No explicit demographic attributes",
    "Missing Values": df.isnull().sum().sum(),
    "Duplicate Records": df.duplicated().sum(),
    "Data Leakage Risk": "Future information must not be used",
    "Dataset Limitation": "Very small dataset",
    "Intended Use": "Educational ML project"
}

for key, value in data_card.items():
    print(key, ":", value)


# ==========================================================
# STEP 3: BUSINESS AND MODEL METRICS
# ==========================================================

print("\nMODEL EVALUATION")
print("=" * 50)

y_true = df['churned']

y_pred = predictions

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

recall = recall_score(
    y_true, y_pred, zero_division=0
)

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


# CONFUSION MATRIX

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)


# CLASSIFICATION REPORT

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Stay", "Churn"],
    zero_division=0
))


# CONFUSION MATRIX GRAPH

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Stay', 'Churn'],
    yticklabels=['Stay', 'Churn']
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.show()


# FALSE POSITIVE AND FALSE NEGATIVE

tn, fp, fn, tp = cm.ravel()

print("\nBUSINESS ERROR ANALYSIS")

print("True Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive:", tp)

print("\nFalse Positive: Customer predicted to churn but stays.")

print("False Negative: Customer predicted to stay but churns.")


# ==========================================================
# STEP 4: RISK REGISTER
# ==========================================================

print("\nRISK REGISTER")
print("=" * 50)

risk_register = [
    {
        "Risk": "Small Dataset",
        "Impact": "Unreliable predictions",
        "Solution": "Collect more customer data"
    },
    {
        "Risk": "Missing Data",
        "Impact": "Incorrect analysis",
        "Solution": "Perform data cleaning"
    },
    {
        "Risk": "Data Leakage",
        "Impact": "Misleading accuracy",
        "Solution": "Use historical data only"
    },
    {
        "Risk": "Biased Predictions",
        "Impact": "Unfair decisions",
        "Solution": "Check model fairness"
    },
    {
        "Risk": "False Predictions",
        "Impact": "Business loss",
        "Solution": "Human review"
    },
    {
        "Risk": "Performance Changes",
        "Impact": "Reduced accuracy",
        "Solution": "Monitor model performance"
    }
]

risk_df = pd.DataFrame(risk_register)

print(risk_df.to_string(index=False))


# ==========================================================
# HUMAN REVIEW AND ABSTENTION
# ==========================================================

print("\nHUMAN REVIEW SYSTEM")

def review_prediction(confidence):

    if confidence < 0.60:
        return "Human Review Required"

    else:
        return "Eligible for Further Review"


confidence_scores = [0.45, 0.75, 0.55, 0.90]

for score in confidence_scores:

    result = review_prediction(score)

    print("Confidence:", score)
    print("Decision:", result)
    print("------------------------")


# ==========================================================
# MONITORING AND ROLLBACK CONDITIONS
# ==========================================================

print("\nMONITORING AND ROLLBACK PLAN")

monitoring_plan = [
    "Monitor accuracy and recall",
    "Check data quality regularly",
    "Review prediction errors",
    "Check model fairness",
    "Stop model use if serious problems occur",
    "Return to the previous approved process"
]

for item in monitoring_plan:
    print("-", item)


# ==========================================================
# PROJECT COMPLETION
# ==========================================================

print("\n" + "=" * 50)
print("CUSTOMER CHURN DATA ANALYSIS COMPLETED")
print("RESPONSIBLE DATA CARD CREATED")
print("BASELINE MODEL EVALUATED")
print("RISK REGISTER CREATED")
print("=" * 50)
