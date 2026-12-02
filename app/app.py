
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "logistic_regression.pkl"

# Load trained model
model = joblib.load(MODEL_PATH)

st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="",
    layout="centered"
)

st.title("Customer Purchase Prediction")
st.write(
    "Predict whether a bank customer is likely "
    "to subscribe to a term deposit."
)

st.subheader("Enter Customer Details")

with st.form("customer_form"):

    age = st.number_input("Age", min_value=18, max_value=100, value=35)

    job = st.selectbox(
        "Job",
        [
            "admin.", "blue-collar", "entrepreneur",
            "housemaid", "management", "retired",
            "self-employed", "services", "student",
            "technician", "unemployed", "unknown"
        ]
    )

    marital = st.selectbox(
        "Marital Status",
        ["married", "single", "divorced"]
    )

    education = st.selectbox(
        "Education",
        ["primary", "secondary", "tertiary", "unknown"]
    )

    default = st.selectbox("Has Credit in Default?", ["no", "yes"])

    balance = st.number_input(
        "Average Yearly Balance (Euros)",
        value=1000
    )

    housing = st.selectbox("Has Housing Loan?", ["no", "yes"])

    loan = st.selectbox("Has Personal Loan?", ["no", "yes"])

    contact = st.selectbox(
        "Contact Communication Type",
        ["cellular", "telephone", "unknown"]
    )

    day = st.number_input(
        "Last Contact Day",
        min_value=1,
        max_value=31,
        value=15
    )

    month = st.selectbox(
        "Last Contact Month",
        [
            "jan", "feb", "mar", "apr", "may", "jun",
            "jul", "aug", "sep", "oct", "nov", "dec"
        ]
    )

    campaign = st.number_input(
        "Contacts During This Campaign",
        min_value=1,
        value=1
    )

    pdays = st.number_input(
        "Days Since Previous Campaign Contact (-1 if never)",
        min_value=-1,
        value=-1
    )

    previous = st.number_input(
        "Previous Contacts",
        min_value=0,
        value=0
    )

    poutcome = st.selectbox(
        "Previous Campaign Outcome",
        ["unknown", "failure", "other", "success"]
    )

    submit = st.form_submit_button("Predict")

if submit:

    input_data = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": day,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Customer is predicted to subscribe.")
    else:
        st.warning("Customer is predicted not to subscribe.")

    st.write(
        f"Estimated subscription probability: "
        f"{probability * 100:.2f}%"
    )
