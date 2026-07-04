"""
app_fastapi.py, Deployment LOKAL via FastAPI (alternatif, sesuai materi sesi 6/7)
==================================================================================
CATATAN: untuk PENGUMPULAN, soal minta Streamlit + GitHub (URL publik). FastAPI di
sini DISEDIAKAN untuk pemahaman & demo lokal, FastAPI hanya bisa di-hosting lokal,
jadi tidak dipakai untuk URL publik. Tapi bagus untuk menunjukkan beda "API backend"
(FastAPI, balas JSON) vs "UI" (Streamlit).

Beda Streamlit vs FastAPI:
  - Streamlit = halaman web + form (buat manusia klik-klik).
  - FastAPI   = endpoint API yang menerima JSON & membalas JSON (buat dipanggil program
                lain / aplikasi). Punya dokumentasi otomatis di /docs (Swagger UI).

Jalankan:
    uvicorn app_fastapi:app --reload
Lalu buka http://127.0.0.1:8000/docs  -> coba endpoint /predict langsung dari browser.
"""

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from preprocessing import TARGET_MAP_INV

model = joblib.load("artifacts/credit_score_pipeline.pkl")
app = FastAPI(title="Credit Score Classifier API")


class CreditFeatures(BaseModel):
    """Skema input = kolom HASIL cleaning (16 numerik + 3 kategorikal + 8 loan biner)."""
    # --- numerik ---
    Annual_Income: float
    Monthly_Inhand_Salary: float
    Num_Bank_Accounts: float
    Num_Credit_Card: float
    Interest_Rate: float
    Num_of_Loan: float
    Delay_from_due_date: float
    Num_of_Delayed_Payment: float
    Changed_Credit_Limit: float
    Num_Credit_Inquiries: float
    Outstanding_Debt: float
    Credit_Utilization_Ratio: float
    Total_EMI_per_month: float
    Amount_invested_monthly: float
    Monthly_Balance: float
    Credit_History_Months: float
    # --- kategorikal ---
    Credit_Mix: str
    Payment_of_Min_Amount: str
    Payment_Behaviour: str
    # --- loan biner (0/1) ---
    Loan_Auto_Loan: int
    Loan_Credit_Builder_Loan: int
    Loan_Debt_Consolidation_Loan: int
    Loan_Home_Equity_Loan: int
    Loan_Mortgage_Loan: int
    Loan_Payday_Loan: int
    Loan_Personal_Loan: int
    Loan_Student_Loan: int


@app.get("/")
def root():
    return {"message": "Credit Score Classifier API. Buka /docs untuk mencoba."}


@app.post("/predict")
def predict(features: CreditFeatures):
    """Terima 1 record nasabah (JSON) -> balas label + probabilitas tiap kelas."""
    input_df = pd.DataFrame([features.model_dump()])
    class_id = int(model.predict(input_df)[0])
    proba = model.predict_proba(input_df)[0]
    return {
        "credit_score": TARGET_MAP_INV[class_id],
        "probabilities": {TARGET_MAP_INV[i]: round(float(p), 4) for i, p in enumerate(proba)},
    }
