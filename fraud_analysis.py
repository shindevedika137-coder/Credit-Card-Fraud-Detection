import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import os

base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

file_path = os.path.join(base_path, "01_Dataset", "creditcard.csv")

df = pd.read_csv(file_path)

print("FIRST 5 TRANSACTIONS:")
print(df.head())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())




print("\nDATASET INFORMATION:")
df.info()


print("\nMISSING VALUES:")
print(df.isnull().sum().sum())


print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())


print("\nSTATISTICAL SUMMARY:")
print(df.describe())




print("\nTRANSACTION CLASS DISTRIBUTION:")

class_counts = df["Class"].value_counts()

print(class_counts)

print("\nTRANSACTION PERCENTAGES:")

print(df["Class"].value_counts(normalize=True) * 100)



plt.figure(figsize=(8, 5))

class_counts = df["Class"].value_counts().sort_index()

sns.barplot(
    x=["Genuine", "Fraud"],
    y=class_counts.values
)

plt.title("Credit Card Fraud vs Genuine Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")


visualization_path = os.path.join(base_path, "03_Visualizations")

os.makedirs(visualization_path, exist_ok=True)


plt.savefig(
    os.path.join(visualization_path, "transaction_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Graph saved successfully!")

plt.show()



plt.figure(figsize=(8, 6))

class_counts = df["Class"].value_counts().sort_index()

plt.pie(
    class_counts.values,
    labels=["Genuine", "Fraud"],
    autopct="%1.2f%%",
    startangle=90
)

plt.title("Genuine vs Fraud Transaction Percentage")

plt.savefig(
    os.path.join(visualization_path, "transaction_percentage.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Percentage graph saved successfully!")



plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="Amount",
    bins=50,
    kde=True
)

plt.title("Distribution of Credit Card Transaction Amounts")
plt.xlabel("Transaction Amount")
plt.ylabel("Number of Transactions")

plt.savefig(
    os.path.join(visualization_path, "amount_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Amount distribution graph saved successfully!")



print("\nBEFORE REMOVING DUPLICATES:")
print("Dataset Shape:", df.shape)

print("Duplicate Records:", df.duplicated().sum())


df = df.drop_duplicates()

print("\nAFTER REMOVING DUPLICATES:")
print("Dataset Shape:", df.shape)

print("Duplicate Records:", df.duplicated().sum())


cleaned_file_path = os.path.join(
    base_path,
    "01_Dataset",
    "creditcard_cleaned.csv"
)

df.to_csv(cleaned_file_path, index=False)

print("\nCleaned dataset saved successfully!")
print("Cleaned Dataset Shape:", df.shape)



from sklearn.model_selection import train_test_split


X = df.drop("Class", axis=1)


y = df["Class"]

print("\nFEATURE DATA SHAPE:")
print(X.shape)

print("\nTARGET DATA SHAPE:")
print(y.shape)

print("\nFEATURE COLUMNS:")
print(X.columns.tolist())



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA SHAPE:")
print(X_train.shape)

print("\nTESTING DATA SHAPE:")
print(X_test.shape)

print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING TARGET DISTRIBUTION:")
print(y_test.value_counts())




from sklearn.ensemble import RandomForestClassifier


model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)


print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

print("Model training completed successfully!")

# STEP 19: MODEL EVALUATION

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    average_precision_score
)

# Predict test data
y_pred = model.predict(X_test)

# Classification Report
print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Genuine", "Fraud"],
    zero_division=0
))


cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)


y_scores = model.predict_proba(X_test)[:, 1]

print("\nAVERAGE PRECISION (PR-AUC):")
print(average_precision_score(y_test, y_scores))


disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Genuine", "Fraud"]
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Random Forest Confusion Matrix")

plt.savefig(
    os.path.join(visualization_path, "confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()



import joblib

model_path = os.path.join(base_path, "04_Model", "fraud_detection_model.pkl")

joblib.dump(model, model_path)

print("\nTrained model saved successfully!")
print("Model location:", model_path)

# STEP 22: FEATURE IMPORTANCE

importances = model.feature_importances_
feature_names = X.columns

feature_importance = pd.Series(
    importances,
    index=feature_names
).sort_values(ascending=False)

plt.figure(figsize=(12, 6))

feature_importance.head(10).plot(kind="bar")

plt.title("Top 10 Important Features for Fraud Detection")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(visualization_path, "feature_importance.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()




report_path = os.path.join(
    base_path,
    "05_Project_Report",
    "model_evaluation_report.txt"
)

with open(report_path, "w") as file:
    file.write("CREDIT CARD FRAUD DETECTION - MODEL REPORT\n")
    file.write("=" * 50 + "\n\n")

    file.write("Model: Random Forest Classifier\n\n")

    file.write("Classification Report:\n")
    file.write(classification_report(
        y_test,
        y_pred,
        target_names=["Genuine", "Fraud"],
        zero_division=0
    ))

    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))

    file.write("\n\nAverage Precision (PR-AUC): ")
    file.write(str(average_precision_score(y_test, y_scores)))

    print("Model evaluation report saved successfully!")