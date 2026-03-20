#importing the dependencies
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBRFClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import pickle


#data loading and understanding 
df = pd.read_csv("Telco-Customer-Churn.csv")
print(df.shape)
print(df.head())
print(df.info())

#dropping customerID column
df = df.drop(columns = ["customerID"])
print(df.head(2))


#printing unique values
numerical_features_list = ["tenure","MonthlyCharges","TotalCharges"]
for col in df.columns:
    if col not in numerical_features_list:
        print(col, df[col].unique())
        print("-"*50)


#handling missing values (FIXED)
print(df.isnull().sum())
print(len(df[df["TotalCharges"] == " "]))

df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
df["TotalCharges"] = df["TotalCharges"].astype(float)
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

print(df.info())


#target distribution
print(df["Churn"].value_counts())


#EDA
print(df.shape)
print(df.columns)
print(df.head(2))
print(df.describe())


#histogram
def plot_histogram(df,column_name):
    plt.figure(figsize = (5,3))
    sns.histplot(df[column_name],kde = True)
    plt.title(f"Distribution of {column_name}")

    col_mean = df[column_name].mean()
    col_median = df[column_name].median()

    plt.axvline(col_mean,color = "red",linestyle ="--",label = "Mean")
    plt.axvline(col_median,color ="green",linestyle ="-",label = "Median")

    plt.legend()
    plt.show()

plot_histogram(df,"tenure")
plot_histogram(df,"MonthlyCharges")
plot_histogram(df,"TotalCharges")


#boxplot
def plot_boxplot(df, column_name):
    plt.figure(figsize =(5,3))
    sns.boxplot(y = df[column_name])
    plt.title(f"Boxplot of {column_name}")
    plt.ylabel(column_name)
    plt.show()

plot_boxplot(df,"tenure")
plot_boxplot(df,"MonthlyCharges")
plot_boxplot(df,"TotalCharges")


#heatmap
plt.figure(figsize=(8,4))
sns.heatmap(df[["tenure","MonthlyCharges","TotalCharges"]].corr(), annot=True , cmap ='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


#categorical plots
object_cols = df.select_dtypes(include = "object").columns.to_list()
object_cols = ["SeniorCitizen"] + object_cols

for col in object_cols:
    plt.figure(figsize=(5,3))
    sns.countplot(x=df[col])
    plt.title(f"Countplot of {col}")
    plt.show()


#target encoding
df["Churn"] = df["Churn"].replace({"Yes":1,"No":0})


#split
x = df.drop(columns = ["Churn"])
y = df["Churn"]

x_train,x_test,y_train,y_test = train_test_split(
    x,y,test_size = 0.2 ,stratify = y,random_state= 42
)

print(y_train.shape)
print(y_train.value_counts())


#✅ CORRECT LABEL ENCODING (NO DATA LEAKAGE)
object_columns = x_train.select_dtypes(include = "object").columns

encoders = {}
for column in object_columns:
    label_encoder = LabelEncoder()
    
    x_train[column] = label_encoder.fit_transform(x_train[column])
    x_test[column] = label_encoder.transform(x_test[column])
    
    encoders[column] = label_encoder

#save encoders
with open("encoders.pkl","wb") as f:
    pickle.dump(encoders,f)

print(x_train.head())


#SMOTE
smote = SMOTE(random_state=42)
x_train_smote,y_train_smote = smote.fit_resample(x_train,y_train)

print(y_train_smote.shape)
print(y_train_smote.value_counts())


#models
models = {
    "Decision Tree":DecisionTreeClassifier(random_state=42),
    "Random Forest":RandomForestClassifier(random_state=42),
    "XGBoost":XGBRFClassifier(random_state = 42)
}

cv_scores={}
for model_name,model in models.items():
    print(f"Training {model_name} with default parameters")
    scores = cross_val_score(model,x_train_smote,y_train_smote,cv=5,scoring = "roc_auc")
    cv_scores[model_name] = scores
    print(f"{model_name} cross-validation ROC-AUC:{np.mean(scores):.2f}")
    print("-"*70)
    print(cv_scores)


#final model
rfc  = RandomForestClassifier(random_state=42)
rfc.fit(x_train_smote,y_train_smote)


#evaluation
y_test_pred = rfc.predict(x_test)

print("Accuracy score:\n",accuracy_score(y_test,y_test_pred))
print("confusion matrix:",confusion_matrix(y_test,y_test_pred))
print("classification report:",classification_report(y_test,y_test_pred))


#save model
model_data = {
    "model":rfc,
    "features_names":x.columns.tolist()
}

with open("customer_churn_model.pkl","wb") as f:
    pickle.dump(model_data,f)


#load model
with open("customer_churn_model.pkl","rb") as f:
    model_data = pickle.load(f)

loaded_model= model_data["model"]
feature_names = model_data["features_names"]


#input
input_data = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
}

input_data_df = pd.DataFrame([input_data])

#encode input
with open("encoders.pkl","rb") as f:
    encoders = pickle.load(f)

for column,encoder in encoders.items():
    input_data_df[column] = encoder.transform(input_data_df[column])

#fix column order
input_data_df = input_data_df[feature_names]


#prediction
prediction = loaded_model.predict(input_data_df)
pred_prob = loaded_model.predict_proba(input_data_df)

print(prediction)
print(f"prediction: {'churn' if prediction[0] == 1 else 'NO churn'}")
print(f"Prediction Probability: {pred_prob}")