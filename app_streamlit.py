"""
app_streamlit.py - Web app lokal buat prediksi Credit Score nasabah.

Modelnya (pipeline .pkl) udah nyimpen semua langkah scaling/encoding/imputasi di
dalamnya, jadi di sini saya tinggal ngumpulin input dari user, rapihin jadi satu
baris DataFrame, terus panggil predict. Input numerik saya kasih batas (min/max)
yang masuk akal biar user nggak bisa masukin angka konyol, dan kolom yang sifatnya
"jumlah" (rekening, kartu, dll) saya bikin integer, bukan desimal.

@st.cache_resource dipakai biar modelnya cukup di-load sekali, nggak di-load ulang
tiap kali user ngeklik sesuatu.

Jalanin: python -m streamlit run app_streamlit.py
"""

import joblib
import pandas as pd
import streamlit as st

from preprocessing import LOAN_COLS, LOAN_TYPES, TARGET_MAP_INV

MODEL_PATH = "artifacts/credit_score_pipeline.pkl"

# Batas & default tiap input numerik: (min, max, default, step).
# Default saya ambil kira-kira dari median data biar app kebuka udah nunjukin
# profil nasabah yang wajar. Batas max saya patok di angka realistis (bukan
# outlier ekstrem di data), biar form-nya enak dipakai.
# Kolom yang nilainya integer (jumlah/hitungan) saya tulis pakai angka bulat
# supaya Streamlit otomatis bikin input-nya integer, bukan desimal.
NUM_CONFIG = {
    "Annual_Income":            (0.0, 200000.0, 37000.0, 1000.0),
    "Monthly_Inhand_Salary":    (0.0, 15000.0, 3000.0, 100.0),
    "Num_Bank_Accounts":        (0, 15, 6, 1),
    "Num_Credit_Card":          (0, 15, 5, 1),
    "Interest_Rate":            (1, 40, 14, 1),
    "Num_of_Loan":              (0, 10, 3, 1),
    "Num_of_Delayed_Payment":   (0, 30, 14, 1),
    "Delay_from_due_date":      (-10, 70, 18, 1),
    "Changed_Credit_Limit":     (-15.0, 40.0, 9.0, 0.5),
    "Num_Credit_Inquiries":     (0, 20, 6, 1),
    "Credit_History_Months":    (0, 400, 219, 1),
    "Outstanding_Debt":         (0.0, 5000.0, 1160.0, 50.0),
    "Credit_Utilization_Ratio": (0.0, 50.0, 32.0, 0.5),
    "Total_EMI_per_month":      (0.0, 2000.0, 70.0, 10.0),
    "Amount_invested_monthly":  (0.0, 2000.0, 130.0, 10.0),
    "Monthly_Balance":          (0.0, 1500.0, 335.0, 50.0),
}

# Label yang lebih enak dibaca daripada nama kolom mentah.
LABELS = {
    "Annual_Income": "Pendapatan Tahunan",
    "Monthly_Inhand_Salary": "Gaji Bulanan (in-hand)",
    "Num_Bank_Accounts": "Jumlah Rekening Bank",
    "Num_Credit_Card": "Jumlah Kartu Kredit",
    "Interest_Rate": "Suku Bunga (%)",
    "Num_of_Loan": "Jumlah Pinjaman",
    "Num_of_Delayed_Payment": "Jumlah Pembayaran Telat",
    "Delay_from_due_date": "Rata-rata Telat dari Jatuh Tempo (hari)",
    "Changed_Credit_Limit": "Perubahan Limit Kredit",
    "Num_Credit_Inquiries": "Jumlah Pengecekan Kredit",
    "Credit_History_Months": "Umur Riwayat Kredit (bulan)",
    "Outstanding_Debt": "Sisa Utang",
    "Credit_Utilization_Ratio": "Rasio Utilisasi Kredit (%)",
    "Total_EMI_per_month": "Total Cicilan per Bulan",
    "Amount_invested_monthly": "Investasi per Bulan",
    "Monthly_Balance": "Saldo Bulanan",
}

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
    st.set_page_config(page_title="Credit Score Classifier", page_icon="💳")
    st.title("Credit Score Classifier")
    st.caption(
        "Masukkan profil keuangan nasabah, lalu model memprediksi credit score-nya: "
        "Poor, Standard, atau Good. Nilai default sudah diisi dengan profil nasabah rata-rata."
    )

    model = get_model()
    data = {}

    st.subheader("Data Numerik")
    left, right = st.columns(2)
    keys = list(NUM_CONFIG.keys())
    half = (len(keys) + 1) // 2
    for i, col in enumerate(keys):
        lo, hi, default, step = NUM_CONFIG[col]
        target = left if i < half else right
        data[col] = target.number_input(
            LABELS[col], min_value=lo, max_value=hi, value=default, step=step
        )

    st.subheader("Data Kategorikal")
    c1, c2, c3 = st.columns(3)
    data["Credit_Mix"] = c1.selectbox("Credit Mix", CATEGORY_OPTIONS["Credit_Mix"])
    data["Payment_of_Min_Amount"] = c2.selectbox(
        "Bayar Minimum?", CATEGORY_OPTIONS["Payment_of_Min_Amount"]
    )
    data["Payment_Behaviour"] = c3.selectbox(
        "Perilaku Pembayaran", CATEGORY_OPTIONS["Payment_Behaviour"]
    )

    st.subheader("Jenis Pinjaman yang Dimiliki")
    loan_cols = st.columns(2)
    for i, (loan, col) in enumerate(zip(LOAN_TYPES, LOAN_COLS)):
        data[col] = int(loan_cols[i % 2].checkbox(loan))

    st.divider()
    if st.button("Prediksi Credit Score", type="primary", use_container_width=True):
        input_df = pd.DataFrame([data])
        class_id = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0]
        label = TARGET_MAP_INV[class_id]
        confidence = proba[class_id]

        # Warna hasil disesuaikan maknanya: Good hijau, Standard kuning, Poor merah.
        pesan = f"Prediksi Credit Score: **{label}**  (keyakinan {confidence:.0%})"
        if label == "Good":
            st.success(pesan)
        elif label == "Standard":
            st.warning(pesan)
        else:
            st.error(pesan)

        st.write("Probabilitas tiap kelas:")
        chart_df = pd.DataFrame(
            {"Probabilitas": [proba[0], proba[1], proba[2]]},
            index=["Poor", "Standard", "Good"],
        )
        st.bar_chart(chart_df)


if __name__ == "__main__":
    main()
