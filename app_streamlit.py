"""
app_streamlit.py, Deployment web LOKAL (Streamlit)
===================================================
UI sederhana untuk memprediksi Credit Score seorang nasabah.

Kenapa UI-nya simpel (input angka & dropdown saja)?
    Komponen penilaian tidak menilai keindahan UI, tapi keterpakaian. Sebagai
    petugas kredit, yang dibutuhkan adalah form yang jelas & anti-salah-input.
    Karena itu input numerik diberi min_value (validasi otomatis) dan kategori
    pakai selectbox (tidak mungkin salah ketik).

Kenapa @st.cache_resource saat memuat model?
    Tanpa cache, model di-load ulang tiap kali user berinteraksi -> berat & lambat.
    cache_resource menyimpan model di memori sekali saja, lalu dipakai ulang.

Jalankan:  python -m streamlit run app_streamlit.py
"""

import joblib
import pandas as pd
import streamlit as st

from preprocessing import (
    CATEGORICAL_COLS, LOAN_COLS, LOAN_TYPES,
    NUM_NORMAL_COLS, NUM_SKEWED_COLS, TARGET_MAP_INV,
)

MODEL_PATH = "artifacts/credit_score_pipeline.pkl"
NUMERIC_COLS = NUM_NORMAL_COLS + NUM_SKEWED_COLS

# Konfigurasi step & min per kolom numerik supaya tombol +/- terasa wajar.
COL_CONFIG = {
    "Credit_Utilization_Ratio": {"step": 0.5,    "min_value": 0.0},
    "Credit_History_Months":    {"step": 1.0,    "min_value": 0.0},
    "Annual_Income":            {"step": 1000.0, "min_value": 0.0},
    "Monthly_Inhand_Salary":    {"step": 100.0,  "min_value": 0.0},
    "Num_Bank_Accounts":        {"step": 1.0,    "min_value": 0.0},
    "Num_Credit_Card":          {"step": 1.0,    "min_value": 0.0},
    "Interest_Rate":            {"step": 1.0,    "min_value": 0.0},
    "Num_of_Loan":              {"step": 1.0,    "min_value": 0.0},
    "Delay_from_due_date":      {"step": 1.0,    "min_value": -30.0},
    "Num_of_Delayed_Payment":   {"step": 1.0,    "min_value": 0.0},
    "Changed_Credit_Limit":     {"step": 1.0,    "min_value": -100.0},
    "Num_Credit_Inquiries":     {"step": 1.0,    "min_value": 0.0},
    "Outstanding_Debt":         {"step": 100.0,  "min_value": 0.0},
    "Total_EMI_per_month":      {"step": 10.0,   "min_value": 0.0},
    "Amount_invested_monthly":  {"step": 10.0,   "min_value": 0.0},
    "Monthly_Balance":          {"step": 100.0,  "min_value": 0.0},
}

# Pilihan kategori yang dikenal model (sesuai data training).
CATEGORY_OPTIONS = {
    "Credit_Mix": ["Good", "Standard", "Bad", "Unknown"],
    "Payment_of_Min_Amount": ["Yes", "No", "NM"],
    "Payment_Behaviour": [
        "Low_spent_Small_value_payments", "High_spent_Medium_value_payments",
        "Low_spent_Medium_value_payments", "High_spent_Large_value_payments",
        "High_spent_Small_value_payments", "Low_spent_Large_value_payments",
    ],
}


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


def main():
    st.title("💳 Credit Score Classifier")
    st.write("Masukkan data nasabah untuk memprediksi credit score (Poor / Standard / Good).")

    model = get_model()
    data = {}

    # --- Input numerik (min_value=0 sebagai validasi anti nilai negatif konyol) ---
    st.subheader("Data Numerik")
    col1, col2 = st.columns(2)
    for i, col in enumerate(NUMERIC_COLS):
        target_col = col1 if i % 2 == 0 else col2
        cfg = COL_CONFIG.get(col, {"step": 1.0, "min_value": 0.0})
        data[col] = target_col.number_input(
            col.replace("_", " "),
            min_value=cfg["min_value"],
            value=cfg["min_value"],
            step=cfg["step"],
        )

    # --- Input kategorikal ---
    st.subheader("Data Kategorikal")
    for col in CATEGORICAL_COLS:
        data[col] = st.selectbox(col.replace("_", " "), CATEGORY_OPTIONS[col])

    # --- Input jenis loan (checkbox -> kolom biner) ---
    st.subheader("Jenis Pinjaman (centang yang dimiliki)")
    loan_check = {}
    cols = st.columns(2)
    for i, (loan, col) in enumerate(zip(LOAN_TYPES, LOAN_COLS)):
        loan_check[col] = cols[i % 2].checkbox(loan)
    for col in LOAN_COLS:
        data[col] = int(loan_check[col])

    if st.button("Prediksi Credit Score", type="primary"):
        input_df = pd.DataFrame([data])
        class_id = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0]
        label = TARGET_MAP_INV[class_id]

        st.success(f"Prediksi Credit Score: **{label}**")
        st.write("Distribusi probabilitas tiap kelas:")
        st.bar_chart({TARGET_MAP_INV[i]: [float(p)] for i, p in enumerate(proba)})


if __name__ == "__main__":
    main()
