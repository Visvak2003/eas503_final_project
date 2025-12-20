import os
from typing import Any, Dict

import requests
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", page_icon="T", layout="centered")

API_BASE_URL = os.getenv("API_URL", "http://localhost:8000")
PREDICT_ENDPOINT = f"{API_BASE_URL}/predict"

st.title("Telco Customer Churn Predictor")
st.write(
    "Enter customer details and submit to get churn prediction from the FastAPI backend."
)
st.caption(f"API: `{API_BASE_URL}`")

st.header("Customer Profile")

user_input: Dict[str, Any] = {}

user_input["gender"] = st.selectbox("Gender", ["Female", "Male"])
user_input["SeniorCitizen"] = st.selectbox(
    "Senior Citizen", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No"
)
user_input["Partner"] = st.selectbox("Partner", ["No", "Yes"])
user_input["Dependents"] = st.selectbox("Dependents", ["No", "Yes"])

st.header("Services")

user_input["PhoneService"] = st.selectbox("Phone Service", ["No", "Yes"])
user_input["MultipleLines"] = st.selectbox(
    "Multiple Lines", ["No", "Yes", "No phone service"]
)
user_input["InternetService"] = st.selectbox(
    "Internet Service", ["DSL", "Fiber optic", "No"]
)
user_input["OnlineSecurity"] = st.selectbox(
    "Online Security", ["No", "Yes", "No internet service"]
)
user_input["OnlineBackup"] = st.selectbox(
    "Online Backup", ["No", "Yes", "No internet service"]
)
user_input["DeviceProtection"] = st.selectbox(
    "Device Protection", ["No", "Yes", "No internet service"]
)
user_input["TechSupport"] = st.selectbox(
    "Tech Support", ["No", "Yes", "No internet service"]
)
user_input["StreamingTV"] = st.selectbox(
    "Streaming TV", ["No", "Yes", "No internet service"]
)
user_input["StreamingMovies"] = st.selectbox(
    "Streaming Movies", ["No", "Yes", "No internet service"]
)

st.header("Billing")

user_input["Contract"] = st.selectbox(
    "Contract", ["Month-to-month", "One year", "Two year"]
)
user_input["PaperlessBilling"] = st.selectbox("Paperless Billing", ["No", "Yes"])
user_input["PaymentMethod"] = st.selectbox(
    "Payment Method",
    [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
)

st.header("Usage & Charges")

user_input["tenure"] = st.slider(
    "Tenure (months)", min_value=0, max_value=72, value=12, step=1
)
user_input["MonthlyCharges"] = st.slider(
    "Monthly Charges", min_value=0.0, max_value=200.0, value=70.0, step=0.5
)
user_input["TotalCharges"] = st.slider(
    "Total Charges", min_value=0.0, max_value=10000.0, value=1000.0, step=50.0
)

st.markdown("---")

if st.button("Predict", type="primary"):
    payload = {"instances": [user_input]}

    with st.spinner("Calling API for prediction..."):
        try:
            resp = requests.post(PREDICT_ENDPOINT, json=payload, timeout=30)
        except requests.RequestException as e:
            st.error(f"Request to API failed: {e}")
        else:
            if resp.status_code != 200:
                st.error(f"API error: HTTP {resp.status_code} - {resp.text}")
            else:
                data = resp.json()
                preds = data.get("predictions", [])
                probs = data.get("probabilities", None)

                if not preds:
                    st.warning("No predictions returned from API.")
                else:
                    pred = preds[0]
                    prob = probs[0] if isinstance(probs, list) and probs else None

                    st.subheader("Prediction Result")
                    churn_label = "Yes" if pred == 1 else "No"
                    st.metric(label="Churn", value=churn_label)
                    if isinstance(prob, (int, float)) and prob == prob:
                        st.metric(label="Churn Probability", value=f"{prob:.2%}")

                    with st.expander("Input Summary"):
                        st.json(user_input)
