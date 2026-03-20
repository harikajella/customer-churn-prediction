# Customer Churn Prediction

## 📌 Project Overview

This project predicts whether a customer will churn (leave a service) using machine learning techniques. It helps businesses identify customers at risk and take preventive actions.

---

## 🛠️ Technologies Used

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* Imbalanced-learn (SMOTE)
* XGBoost

---

## 📊 Dataset

* Telco Customer Churn Dataset
* Contains customer details like tenure, services, billing, and churn status

---

## ⚙️ Steps Performed

1. Data Loading and Cleaning
2. Handling Missing Values
3. Exploratory Data Analysis (EDA)
4. Encoding Categorical Features
5. Handling Imbalanced Data using SMOTE
6. Train-Test Split
7. Model Training:

   * Decision Tree
   * Random Forest
   * XGBoost
8. Model Evaluation:

   * ROC-AUC Score
   * Confusion Matrix
   * Classification Report

---

## 🤖 Model Used

**Random Forest Classifier** (selected based on performance)

---

## 📈 Evaluation Metrics

* Accuracy Score
* ROC-AUC Score
* Precision, Recall, F1-score

👉 Focus is on **Recall and F1-score** to correctly identify churn customers.

---

## 🎯 Key Insights

* Customers with shorter tenure are more likely to churn
* Higher monthly charges increase churn probability
* Month-to-month contract users churn more

---

## 🚀 Conclusion

The model successfully predicts customer churn and can help businesses reduce customer loss by identifying high-risk customers early.

---

## 🔮 Future Improvements

* Hyperparameter tuning
* Use OneHotEncoding for better performance
* Try advanced models like LightGBM or CatBoost
* Deploy as a web application

---

## 📁 Project Structure

```
customer-churn-prediction/
│── customer_churn_prediction.py
│── README.md
│── requirements.txt
│── Telco-Customer-Churn.csv
```

---

## 🙌 Author

* Harika Jella
