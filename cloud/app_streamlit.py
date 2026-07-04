"""
cloud/app_streamlit.py, Streamlit yang memanggil ENDPOINT SageMaker (AWS)
==========================================================================
Beda dengan versi lokal yang memuat .pkl langsung, versi cloud ini MENGIRIM
input ke endpoint SageMaker lewat boto3, lalu menampilkan hasilnya.

boto3 mengambil kredensial AWS dari:
  - instance profile EC2 (LabInstanceProfile) bila dijalankan di EC2, ATAU
  - ~/.aws/credentials bila dijalankan lokal.

Dijalankan di EC2:  ENDPOINT_NAME=credit-score-endpoint python -m streamlit run app_streamlit.py --server.port 8501
"""

import json
import os

import boto3
import pandas as pd
import streamlit as st
from botocore.exceptions import ClientError, NoCredentialsError

ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "credit-score-endpoint")
REGION = os.environ.get("AWS_REGION", "us-east-1")

NUM_NORMAL = ["Credit_Utilization_Ratio", "Credit_History_Months"]
NUM_SKEWED = [
    "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts", "Num_Credit_Card",
    "Interest_Rate", "Num_of_Loan", "Delay_from_due_date", "Num_of_Delayed_Payment",
    "Changed_Credit_Limit", "Num_Credit_Inquiries", "Outstanding_Debt",
    "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance",
]
NUMERIC_COLS = NUM_NORMAL + NUM_SKEWED
CATEGORY_OPTIONS = {
    "Credit_Mix": ["Good", "Standard", "Bad", "Unknown"],
    "Payment_of_Min_Amount": ["Yes", "No", "NM"],
    "Payment_Behaviour": [
        "Low_spent_Small_value_payments", "High_spent_Medium_value_payments",
        "Low_spent_Medium_value_payments", "High_spent_Large_value_payments",
        "High_spent_Small_value_payments", "Low_spent_Large_value_payments",
    ],
}
LOAN_TYPES = ["Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan", "Home Equity Loan",
              "Mortgage Loan", "Payday Loan", "Personal Loan", "Student Loan"]
LOAN_COLS = ["Loan_Auto_Loan", "Loan_Credit_Builder_Loan", "Loan_Debt_Consolidation_Loan",
             "Loan_Home_Equity_Loan", "Loan_Mortgage_Loan", "Loan_Payday_Loan",
             "Loan_Personal_Loan", "Loan_Student_Loan"]


@st.cache_resource
def get_runtime_client():
    return boto3.client("sagemaker-runtime", region_name=REGION)


def invoke_endpoint(record: dict) -> dict:
    """Kirim satu baris (dict fitur) ke endpoint SageMaker, kembalikan hasil JSON."""
    runtime = get_runtime_client()
    payload = {"instances": [record]}
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )
    return json.loads(response["Body"].read().decode("utf-8"))


def main():
    st.title("💳 Credit Score Classifier (AWS SageMaker)")
    st.caption(f"Endpoint: {ENDPOINT_NAME} | Region: {REGION}")

    record = {}
    st.subheader("Data Numerik")
    c1, c2 = st.columns(2)
    for i, col in enumerate(NUMERIC_COLS):
        tgt = c1 if i % 2 == 0 else c2
        record[col] = tgt.number_input(col.replace("_", " "), min_value=0.0, value=0.0)

    st.subheader("Data Kategorikal")
    for col, opts in CATEGORY_OPTIONS.items():
        record[col] = st.selectbox(col.replace("_", " "), opts)

    st.subheader("Jenis Pinjaman")
    cols = st.columns(2)
    for i, (loan, col) in enumerate(zip(LOAN_TYPES, LOAN_COLS)):
        record[col] = int(cols[i % 2].checkbox(loan))

    if st.button("Prediksi (via SageMaker)", type="primary"):
        try:
            result = invoke_endpoint(record)
        except NoCredentialsError:
            st.error("Kredensial AWS tidak ditemukan. Di EC2: pasang LabInstanceProfile. "
                     "Lokal: konfigurasi ~/.aws/credentials.")
        except ClientError as e:
            st.error(f"AWS error: {e.response['Error'].get('Message', str(e))}")
        else:
            label = result["labels"][0]
            probs = result["probabilities"][0]
            st.success(f"Prediksi Credit Score: **{label}**")
            st.bar_chart({"Poor": [probs[0]], "Standard": [probs[1]], "Good": [probs[2]]})


if __name__ == "__main__":
    main()
