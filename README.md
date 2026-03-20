# Customer Churn Prediction

## Project Overview

This project predicts customer churn using machine learning techniques. It helps identify customers who are likely to leave the service.

---

## Technologies Used

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* Imbalanced-learn (SMOTE)
* XGBoost

---

## Methodology

* Data cleaning and preprocessing
* Handling missing values
* Exploratory Data Analysis (EDA)
* Encoding categorical variables
* Handling class imbalance using SMOTE
* Model training and evaluation

---

## Models Used

* Decision Tree
* Random Forest
* XGBoost

Random Forest was selected as the final model based on cross-validation performance using ROC-AUC.

---

## Evaluation

* ROC-AUC Score
* Confusion Matrix
* Classification Report

Focus is given to recall and F1-score due to class imbalance.

---

## Project Structure

```
customer-churn-prediction/
│── customer_churn_prediction.py
│── README.md
│── Telco-Customer-Churn.csv
