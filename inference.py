"""
inference.py, Kode inferencing untuk deployment LOKAL
======================================================
File ini memuat model .pkl hasil pipeline dan menyediakan satu fungsi prediksi
yang dipakai oleh app_streamlit.py.

Catatan penting soal kontrak input:
    Seluruh logika scaling/encoding/imputasi sudah TER-ENKAPSULASI di dalam
    pipeline .pkl (ColumnTransformer + model). Jadi inference cukup menerima
    SATU baris DataFrame berisi kolom-kolom HASIL cleaning (16 numerik + 3
    kategorikal + 8 kolom loan biner), bukan data mentah. Streamlit yang
    bertugas mengumpulkan input pengguna ke dalam skema kolom tersebut.
"""

from pathlib import Path

import joblib
import pandas as pd

from preprocessing import TARGET_MAP_INV

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "artifacts" / "credit_score_pipeline.pkl"


def load_model():
    """Muat pipeline .pkl. joblib.load mengembalikan objek sklearn Pipeline utuh."""
    return joblib.load(MODEL_PATH)


def predict(model, input_df: pd.DataFrame) -> dict:
    """
    Jalankan prediksi untuk satu baris input.
    Return: label (string), id kelas (int), dan probabilitas tiap kelas.
    """
    class_id = int(model.predict(input_df)[0])
    proba = model.predict_proba(input_df)[0]
    return {
        "label": TARGET_MAP_INV[class_id],          # 0/1/2 -> Poor/Standard/Good
        "class_id": class_id,
        "probabilities": {TARGET_MAP_INV[i]: float(p) for i, p in enumerate(proba)},
    }


if __name__ == "__main__":
    # Smoke test cepat dengan satu contoh dummy (cek model bisa dimuat & memprediksi).
    model = load_model()
    sample = pd.DataFrame([{
        "Annual_Income": 20000.0, "Monthly_Inhand_Salary": 1600.0,
        "Num_Bank_Accounts": 6, "Num_Credit_Card": 8, "Interest_Rate": 32,
        "Num_of_Loan": 3, "Delay_from_due_date": 23, "Num_of_Delayed_Payment": 9,
        "Changed_Credit_Limit": 10.3, "Num_Credit_Inquiries": 11.0,
        "Outstanding_Debt": 2500.0, "Credit_Utilization_Ratio": 27.5,
        "Total_EMI_per_month": 92.5, "Amount_invested_monthly": 80.0,
        "Monthly_Balance": 303.9, "Credit_History_Months": 116,
        "Credit_Mix": "Standard", "Payment_of_Min_Amount": "Yes",
        "Payment_Behaviour": "High_spent_Small_value_payments",
        "Loan_Auto_Loan": 0, "Loan_Credit_Builder_Loan": 0,
        "Loan_Debt_Consolidation_Loan": 0, "Loan_Home_Equity_Loan": 0,
        "Loan_Mortgage_Loan": 1, "Loan_Payday_Loan": 0,
        "Loan_Personal_Loan": 1, "Loan_Student_Loan": 1,
    }])
    print(predict(model, sample))
