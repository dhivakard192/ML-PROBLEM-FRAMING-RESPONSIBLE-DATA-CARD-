# ML-PROBLEM-FRAMING-RESPONSIBLE-DATA-CARD-

Customer Churn Prediction Using Machine Learning

Project Overview

This project focuses on analyzing customer behavior and identifying customers who are likely to leave a service using Machine Learning concepts.

The project uses Python for data analysis, visualization, baseline prediction, model evaluation, and responsible AI practices.

Objectives

- Analyze customer churn patterns.
- Understand customer behavior.
- Identify factors related to customer churn.
- Evaluate prediction performance using ML metrics.
- Identify risks and limitations in the dataset.
- Apply responsible AI practices.

Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

Dataset Information

Dataset: "customer-churn-training.csv"

The dataset contains customer information such as:

- Plan Type
- Monthly Spending (INR)
- Support Tickets
- Last Login Days
- Churn Status

Target Variable: "churned"

- "0" – Customer stays
- "1" – Customer leaves

Project Implementation

Step 1: Data Analysis and Visualization

- Loaded the customer churn dataset.
- Checked dataset shape and information.
- Identified missing values and duplicate records.
- Analyzed customer churn distribution.
- Visualized churn patterns.
- Studied customer behavior based on plan type, monthly spending, support tickets, and login inactivity.
- Calculated majority-class baseline accuracy.

Step 2: Responsible Data Card

- Documented dataset information.
- Identified missing values and duplicate records.
- Reviewed data leakage risks.
- Identified dataset limitations.
- Defined the intended educational use of the dataset.

Step 3: Business and Model Metrics

Evaluated the baseline predictions using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

Also analyzed:

- True Positive
- True Negative
- False Positive
- False Negative

Step 4: Risk Register

Identified important project risks:

- Small Dataset
- Missing Data
- Data Leakage
- Biased Predictions
- False Predictions
- Performance Changes

Included human review, monitoring, and rollback conditions.

Project Structure

Customer-Churn-Prediction/
│
├── customer-churn-training.csv
├── customer_churn_prediction.ipynb
└── README.md

How to Run the Project

1. Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_LINK

2. Install the required libraries:

pip install pandas numpy matplotlib seaborn scikit-learn

3. Open Jupyter Notebook:

jupyter notebook

4. Open the project notebook and run the cells.

Key Learnings

- Data preprocessing and exploratory data analysis.
- Data visualization using Python.
- Understanding customer churn patterns.
- Classification evaluation metrics.
- Responsible AI and risk management.
- Human review and model monitoring.

Project Status

Completed: Initial data analysis, baseline evaluation, responsible data documentation, and risk assessment.

Note: The current implementation evaluates a majority-class baseline and does not yet train a separate Machine Learning classification model.



⭐ If you find this project useful, feel free to star the repository!
