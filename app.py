import pickle
import pandas as pd
import numpy as np
import streamlit as st


# Load model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)


# Load scaler
try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except:
    scaler = None


# Preprocess and predict function
def preprocess_and_predict(features):

    # Convert to DataFrame
    input_data = pd.DataFrame([features])

    # Required columns
    required_columns = [
        'Age',
        'AnnualIncome',
        'SpendingScore',
        'Gender_Male',
        'MaritalStatus_Single'
    ]

    # Add missing columns
    for col in required_columns:
        if col not in input_data.columns:
            input_data[col] = 0

    # Correct column order
    input_data = input_data[required_columns]

    # Scaling
    if scaler is not None:
        input_data = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_data)

    # Probability
    probability = model.predict_proba(input_data)[:, 1]

    return prediction[0], probability[0]


# Streamlit title
st.title("Customer Purchase Prediction App")


# User inputs
age = st.number_input(
    "Age",
    18,
    100,
    25
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

gender = 1 if gender == "Male" else 0


annual_income = st.number_input(
    "Annual Income",
    0,
    1000000,
    35000
)


spending_score = st.number_input(
    "Spending Score",
    0,
    100,
    50
)


marital_status = st.selectbox(
    "Marital Status",
    ["Single", "Married"]
)

marital_status = 1 if marital_status == "Single" else 0


# Features
features = {
    'Age': age,
    'AnnualIncome': annual_income,
    'SpendingScore': spending_score,
    'Gender_Male': gender,
    'MaritalStatus_Single': marital_status
}


# Prediction
if st.button("Predict"):

    prediction, probability = preprocess_and_predict(features)

    if prediction == 1:

        st.success(
            f"Customer is likely to PURCHASE "
            f"(Probability: {probability:.2f})"
        )

    else:

        st.error(
            f"Customer is NOT likely to purchase "
            f"(Probability: {probability:.2f})"
        )