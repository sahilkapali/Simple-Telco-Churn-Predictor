# 📡 Telecom Customer Churn Prediction System

An end-to-end Machine Learning classification project and interactive Streamlit web application that predicts customer churn risk for a telecom company and recommends targeted retention actions.

## 🎯 Business Problem & Objective
Acquiring a new telecom customer costs significantly more than retaining an existing one. Using the IBM Telco Customer Churn dataset (7,043 customers, 21 attributes), this system identifies customers at high risk of canceling their subscription so retention teams can intervene early.

- **Cost Asymmetry Insight:** Missing a churning customer (False Negative) costs ~$600 in lost annual revenue, whereas offering a retention incentive (False Positive) costs ~$20. Therefore, models were optimized primarily for **Recall** on the churn class.

## 🛠️ Tech Stack
- **Language:** Python 3
- **Data Analysis & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** Scikit-Learn (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `StandardScaler`, `GridSearchCV`)
- **Model Serialization:** Joblib
- **Web Application:** Streamlit

## 📊 Model Performance Summary
After exploratory data analysis, missing-value imputation (`TotalCharges`), One-Hot Encoding, and leak-free train/test scaling (`80/20` stratified split), three models were evaluated and tuned via 5-Fold Cross-Validation:

| Model | Test Accuracy | Churn Precision | Churn Recall | Churn F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Default) | 80.55% | 65.72% | 55.88% | 60.40% |
| Decision Tree (Default) | 74.10% | 51.25% | 49.20% | 49.80% |
| Random Forest (Default) | 78.57% | 62.16% | 49.20% | 54.93% |
| **Random Forest (Tuned, `max_depth=5`, `class_weight='balanced'`)** | **74.00%** | **50.00%** | **83.00%** | **63.00%** |

## 📁 Project Structure
```text
telco-churn-prediction/
├── data/                   # Raw Telco Customer Churn CSV dataset
├── models/                 # Saved Random Forest model, StandardScaler, and feature columns
├── notebooks/              # Jupyter Notebook with EDA, preprocessing, training, and tuning
├── app.py                  # Interactive Streamlit prediction application
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation