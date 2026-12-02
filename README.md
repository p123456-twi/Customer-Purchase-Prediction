## Live Demo

Try the deployed application here:

[Customer Purchase Prediction – Live App](https://customer-purchase-prediction-dfpizqkbjyk6kjg9ycdw6j.streamlit.app/)

## Project Overview

This machine learning application predicts whether a bank customer is likely to subscribe to a term deposit using customer and campaign-related information.

The project includes:
- Exploratory Data Analysis (EDA)
- Data preprocessing and feature engineering
- Logistic Regression and Random Forest model comparison
- Model evaluation using Precision, Recall, F1-score, and ROC-AUC
- Feature importance analysis
- Interactive prediction interface built with Streamlit
# Customer Purchase Prediction

## Project Overview
Customer Purchase Prediction is a Machine Learning classification project that predicts whether a customer will subscribe to a term deposit based on customer and campaign-related information.

The project uses the Bank Marketing dataset and compares Logistic Regression and Random Forest models.

## Objectives
- Analyze customer marketing data.
- Build and evaluate classification models.
- Compare model performance using evaluation metrics.
- Predict customer purchase outcomes through a web application.
- Understand important features influencing model predictions.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## Dataset
The project uses the UCI Bank Marketing dataset.

- Records: 45,211
- Target column: `y`
- Target values: `yes` or `no`

The `duration` column was excluded from model training to avoid target leakage, because call duration is only known after the marketing call.

## Machine Learning Models
1. Logistic Regression
2. Random Forest Classifier

## Model Evaluation

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 75.48% | 26.62% | 62.38% | 37.32% | 0.7722 |
| Random Forest | 88.07% | 48.83% | 41.30% | 44.75% | 0.7913 |

Random Forest achieved higher accuracy, precision, F1 score, and ROC-AUC in this experiment. Logistic Regression achieved higher recall.

## Project Features
- Exploratory Data Analysis
- Data preprocessing
- Model training
- Model comparison
- Feature importance visualization
- Customer purchase prediction
- Interactive Streamlit web application

## How to Run the Project

Clone or download the repository, then open the project folder in your terminal.

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib joblib streamlit
```

Run the web application:

```bash
python -m streamlit run app/app.py
```

## Feature Importance
A Random Forest feature importance analysis was performed to identify which customer and campaign features contributed most to the model's predictions.

The feature importance graph is saved in the `models` folder.

## Project Structure

```text
Customer-Purchase-Prediction/
├── app/
│   └── app.py
├── data/
│   └── bank.csv
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── model_comparison.csv
│   └── feature_importance.png
├── src/
│   ├── inspect_data.py
│   ├── eda.py
│   ├── train.py
│   ├── compare_models.py
│   └── feature_importance.py
└── README.md
```

## Disclaimer
This project is for educational and portfolio purposes. Predictions are estimates from a trained machine learning model and should not be treated as guaranteed customer behavior.