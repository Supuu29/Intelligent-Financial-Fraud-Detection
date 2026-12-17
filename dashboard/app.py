
import streamlit as st
import pandas as pd
import requests

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="💳",
    layout="wide"
)

API_URL = "https://financial-fraud-detection-api-4ciw.onrender.com/predict"

st.title("Intelligent Financial Fraud Detection System")

st.write(
    "Analyze financial transactions and identify "
    "potential fraudulent activities using Machine Learning."
)

st.success("Fraud Detection Dashboard is running!")

# Dashboard Overview
st.header("Dashboard Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Transactions", "284,807")

with col2:
    st.metric("Fraud Transactions", "492")

with col3:
    st.metric("Fraud Percentage", "0.17%")

# Transaction Distribution
st.header("Transaction Distribution")

distribution = pd.DataFrame({
    "Transaction Type": ["Genuine", "Fraud"],
    "Count": [284315, 492]
})

st.bar_chart(
    distribution,
    x="Transaction Type",
    y="Count"
)

# Fraud Analysis
st.header("Fraud Analysis")

col1, col2 = st.columns(2)

with col1:
    st.metric("Average Fraud Amount", "$122.21")

with col2:
    st.metric("Average Genuine Amount", "$88.29")

st.info(
    "Fraud transactions represent only 0.17% "
    "of the total dataset."
)

# Transaction Prediction
st.header("Transaction Prediction")

st.write("Upload a CSV containing all 30 transaction features.")

uploaded_file = st.file_uploader(
    "Upload Transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    uploaded_data = pd.read_csv(uploaded_file)

    st.write("Dataset Preview")
    st.dataframe(uploaded_data.head())

    if st.button("Predict Transactions"):

        try:
            if len(uploaded_data) == 0:
                st.error("CSV file is empty.")

            elif len(uploaded_data.columns) != 30:
                st.error("CSV must contain exactly 30 transaction features.")

            else:
                results = []

                with st.spinner("Predicting transactions..."):

                    for _, row in uploaded_data.iterrows():

                        response = requests.post(
                            API_URL,
                            json=row.to_dict()
                        )

                        if response.status_code != 200:
                            raise ValueError(response.json().get("error", "API error"))

                        results.append(response.json())

                results_df = pd.DataFrame(results)

                final_df = pd.concat(
                    [uploaded_data.reset_index(drop=True),
                     results_df],
                    axis=1
                )

                st.success("Predictions completed successfully!")

                st.dataframe(final_df)

        except Exception as e:
            st.error(f"Prediction failed: {e}")
