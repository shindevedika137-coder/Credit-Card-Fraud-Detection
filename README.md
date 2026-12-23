# Credit Card Fraud Detection Using Machine Learning

## Project Overview
This project uses Machine Learning to identify potentially fraudulent credit card transactions. A Random Forest Classifier is trained to distinguish between genuine and fraudulent transactions.

## Objectives
- Analyze credit card transaction data.
- Understand genuine and fraudulent transaction patterns.
- Clean and prepare the dataset.
- Train a Random Forest classification model.
- Evaluate model performance.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- VS Code

## Dataset Information
- Original records: 284,807
- Records after duplicate removal: 283,726
- Features: 30
- Target column: Class
- 0 = Genuine transaction
- 1 = Fraudulent transaction

## Project Structure

```text
Credit_Card_Fraud_Detection/
│
├── 01_Dataset/
│   ├── creditcard.csv
│   └── creditcard_cleaned.csv
│
├── 02_Python_Code/
│   └── fraud_analysis.py
│
├── 03_Visualizations/
│   ├── class_distribution.png
│   ├── percentage_distribution.png
│   ├── amount_distribution.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── 04_Model/
│   └── fraud_detection_model.pkl
│
├── 05_Project_Report/
│   └── model_evaluation_report.txt
│
└── README.md
```

## Machine Learning Model
**Random Forest Classifier**

The dataset was divided into:
- 80% Training data
- 20% Testing data

Class balancing was handled using `class_weight="balanced"`.

## Model Performance

| Metric | Fraud Class |
|---|---:|
| Precision | 0.95 |
| Recall | 0.73 |
| F1-Score | 0.82 |
| Average Precision (PR-AUC) | 0.8012 |

## Conclusion
The Random Forest model successfully detects many fraudulent transactions. However, some fraudulent transactions are still missed, so further improvements can be explored.

## Author
**Vedika Shinde**

Aspiring Data Scientist | AI & Data Science Student