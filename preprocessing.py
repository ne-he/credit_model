"""
preprocessing.py, Tahap 2 dari pipeline (OOP)
===============================================
Berisi SELURUH logika pembersihan & transformasi data, dibungkus dalam class
`Preprocessing`. Dibagi menjadi dua kelompok besar:

  A. CLEANING SEBELUM SPLIT  (method-method di bagian `clean_data`)
     Operasi yang WAJIB dilakukan ke seluruh data sebelum train/test split,
     karena kalau formatnya belum benar kita tidak bisa scaling/encoding/imputasi.
     Contoh: buang kolom non-prediktif, pecah Type_of_Loan, buang underscore
     pada kolom numerik, konversi Credit_History_Age jadi bulan, tandai marker
     missing yang spesifik (Credit_Mix '_', Payment_of_Min_Amount 'NM', dst).

  B. PREPROCESSING SETELAH SPLIT  (method `build_preprocessor`)
     Hanya ADA 3 langkah yang sengaja kita tunda sampai SETELAH split, supaya
     statistiknya (mean/median/kategori) HANYA belajar dari data training ->
     mencegah DATA LEAKAGE:
        1. Imputasi   (mean/median), bergantung distribusi data
        2. Scaling    (StandardScaler/RobustScaler)
        3. Encoding   (OneHotEncoder, dengan handle_unknown='ignore')

Kenapa scaling & imputasi harus setelah split?
    StandardScaler memakai rumus (x - mean) / std, dan imputasi mean/median
    memakai statistik data. Kalau statistik dihitung dari SELURUH data, maka
    karakteristik data test "bocor" ke proses training (data leakage), sehingga
    model jadi terlalu optimis dan susah generalisasi ke data baru.

Kenapa encoding harus setelah split + handle_unknown='ignore'?
    Di produksi bisa muncul kategori baru yang tidak pernah dilihat saat training.
    handle_unknown='ignore' membuat kategori asing di-encode jadi semua-nol
    (bukan error), jadi pipeline tetap jalan menerima data baru.
"""

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

# ----------------------------------------------------------------------------
# KONFIGURASI KOLOM
# Daftar kolom ini adalah HASIL dari eksperimen di notebook (01_eksplorasi_modeling.ipynb).
# Di pipeline kita tinggal pakai kesimpulannya, biar cepat dan konsisten.
# ----------------------------------------------------------------------------

# 1) Kolom yang DIBUANG (feature selection). Alasan tiap kolom:
#    - Identifikasi murni (tidak punya predictive power): Unnamed: 0, ID, Customer_ID, Name, SSN
#    - Penanda waktu transaksi (tidak logis menentukan credit score): Month
#    - Berpotensi bias diskriminatif terhadap demografi: Occupation, Age
DROP_COLS = ["Unnamed: 0", "ID", "Customer_ID", "Name", "SSN", "Month", "Occupation", "Age"]

# 2) Kolom yang seharusnya numerik tapi terbaca object karena ada underscore/garbage.
#    Akan dibersihkan (buang underscore) lalu dipaksa jadi numerik.
NUMERIC_DIRTY_COLS = [
    "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment",
    "Changed_Credit_Limit", "Outstanding_Debt", "Amount_invested_monthly",
]

# 3) Kolom numerik yang nilai NEGATIF-nya TIDAK MASUK AKAL -> diubah jadi NaN.
#    (Tidak mungkin punya -1 rekening bank, -100 pinjaman, dst.)
INVALID_IF_NEGATIVE = [
    "Num_Bank_Accounts", "Num_of_Loan", "Num_of_Delayed_Payment", "Num_Credit_Inquiries",
]
#    Catatan: Delay_from_due_date & Changed_Credit_Limit JUSTRU boleh negatif
#    (bayar sebelum jatuh tempo / limit kredit berubah turun) -> TIDAK di-NaN-kan.

# 4) Pembagian kolom numerik bersih untuk scaling (hasil cek skewness & % outlier di notebook):
#    - skew <= 0.5 dan outlier <= 5%  -> distribusi ~normal -> StandardScaler + imputasi MEAN
#    - selain itu (skewed / banyak outlier) -> RobustScaler + imputasi MEDIAN
NUM_NORMAL_COLS = ["Credit_Utilization_Ratio", "Credit_History_Months"]
NUM_SKEWED_COLS = [
    "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts", "Num_Credit_Card",
    "Interest_Rate", "Num_of_Loan", "Delay_from_due_date", "Num_of_Delayed_Payment",
    "Changed_Credit_Limit", "Num_Credit_Inquiries", "Outstanding_Debt",
    "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance",
]

# 5) Kolom kategorikal yang akan di-OneHotEncode.
CATEGORICAL_COLS = ["Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]

# 6) 8 jenis loan yang akan dijadikan kolom biner (multi-hot) dari Type_of_Loan.
LOAN_TYPES = [
    "Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan", "Home Equity Loan",
    "Mortgage Loan", "Payday Loan", "Personal Loan", "Student Loan",
]
LOAN_COLS = ["Loan_" + re.sub(r"[^A-Za-z]+", "_", t).strip("_") for t in LOAN_TYPES]

TARGET_COL = "Credit_Score"
# Mapping target -> angka. Urutan ordinal logis: Poor < Standard < Good.
# WAJIB numerik karena beberapa model (mis. XGBoost) tidak menerima label string.
TARGET_MAP = {"Poor": 0, "Standard": 1, "Good": 2}
TARGET_MAP_INV = {v: k for k, v in TARGET_MAP.items()}


class Preprocessing:
    """Membersihkan data mentah (sebelum split) dan membangun ColumnTransformer (setelah split)."""

    def __init__(self):
        # Atribut: simpan daftar kolom akhir supaya bisa dicek dari luar bila perlu.
        self.num_normal = NUM_NORMAL_COLS
        self.num_skewed = NUM_SKEWED_COLS
        self.categorical = CATEGORICAL_COLS
        self.loan_cols = LOAN_COLS

    # ========================================================================
    # BAGIAN A, CLEANING SEBELUM SPLIT
    # ========================================================================

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Orkestrasi seluruh pembersihan sebelum split. Tiap langkah dipecah jadi
        method terpisah supaya mudah dibaca, diuji, dan dimodifikasi satu-satu.
        """
        df = df.copy()
        df = self._encode_loan_type(df)      # pecah Type_of_Loan jadi kolom biner
        df = self._fix_numeric_columns(df)    # buang underscore + konversi tahun->bulan
        df = self._handle_invalid_numeric(df) # nilai mustahil (negatif) -> NaN
        df = self._handle_categorical(df)     # marker missing spesifik tiap kolom
        df = df.drop(columns=DROP_COLS, errors="ignore")  # buang kolom non-prediktif
        return df

    def _encode_loan_type(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Type_of_Loan berisi BANYAK kategori dalam satu sel, contoh:
            "Personal Loan, Student Loan, and Mortgage Loan"
        Model ML tidak bisa memproses banyak kategori sekaligus dalam satu kolom.
        Solusi: untuk tiap jenis loan, buat kolom biner (1 = punya, 0 = tidak).
        "Not Specified" / NaN -> semua kolom loan 0 (artinya: tidak diketahui/None).
        Kolom asli dibuang karena sudah tidak diperlukan.
        """
        text = df["Type_of_Loan"].fillna("").astype(str)
        for loan, col in zip(LOAN_TYPES, LOAN_COLS):
            # cari nama loan persis di dalam teks; "Not Specified" tidak ada di LOAN_TYPES
            df[col] = text.str.contains(re.escape(loan), case=False).astype(int)
        return df.drop(columns=["Type_of_Loan"], errors="ignore")

    def _fix_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Tiga jenis anomali pada kolom numerik:
          1. Trailing underscore di akhir angka (mis. "20364.57_") -> buang underscore.
          2. Nilai tidak valid murni (mis. "__-333__") -> jadi NaN.
          3. Credit_History_Age "X Years and Y Months" -> konversi ke TOTAL BULAN
             (X*12 + Y). Dipilih satuan bulan, bukan tahun, agar tidak kehilangan
             informasi akibat pembulatan desimal.
        """
        for col in NUMERIC_DIRTY_COLS:
            cleaned = df[col].astype(str).str.replace("_", "", regex=False).str.strip()
            df[col] = pd.to_numeric(cleaned, errors="coerce")  # garbage -> NaN otomatis

        df["Credit_History_Months"] = df["Credit_History_Age"].apply(self._history_to_months)
        df = df.drop(columns=["Credit_History_Age"], errors="ignore")
        return df

    @staticmethod
    def _history_to_months(value) -> float:
        """
        STATIC METHOD: utilitas murni, tidak butuh `self` maupun atribut objek.
        Mengubah teks "9 Years and 8 Months" -> 9*12 + 8 = 116 (bulan).
        Ditandai @staticmethod supaya jelas: ini fungsi bantu, bukan perilaku objek.
        """
        if pd.isna(value):
            return np.nan
        m = re.search(r"(\d+)\s*Years?.*?(\d+)\s*Months?", str(value))
        if m:
            return int(m.group(1)) * 12 + int(m.group(2))
        return np.nan

    def _handle_invalid_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        """Nilai negatif yang mustahil secara logika -> NaN (nanti diimputasi)."""
        for col in INVALID_IF_NEGATIVE:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[df[col] < 0, col] = np.nan
        return df

    def _handle_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Penanganan marker missing yang BERBEDA tiap kolom kategorikal, keputusan
        diambil setelah membandingkan distribusi tiap kategori terhadap target:

          - Credit_Mix '_'      -> jadi kategori baru 'Unknown'. Jumlahnya signifikan
                                  & distribusinya khas, jadi disatukan ke modus malah
                                  merusak distribusi. Lebih baik kategori sendiri.
          - Payment_of_Min '_NM' -> DIPERTAHANKAN sebagai 'NM' (Not Mentioned). Pola
                                  distribusinya beda dari Yes/No -> ini missing yang
                                  informatif (MNAR), jadi punya daya prediksi.
          - Payment_Behaviour '!@9#%8' -> random string tanpa makna & distribusinya
                                  mirip kategori lain (daya prediksi lemah) -> NaN,
                                  lalu diimputasi most_frequent di dalam pipeline.
        """
        df["Credit_Mix"] = df["Credit_Mix"].replace("_", "Unknown")
        # 'NM' pada Payment_of_Min_Amount sengaja dibiarkan apa adanya.
        df["Payment_Behaviour"] = df["Payment_Behaviour"].replace("!@9#%8", np.nan)
        return df

    @staticmethod
    def encode_target(y: pd.Series) -> pd.Series:
        """
        STATIC METHOD: ubah label target string -> angka (Poor=0, Standard=1, Good=2).
        Wajib numerik karena XGBoost menolak target kategorikal string.
        """
        return y.map(TARGET_MAP).astype(int)

    # ========================================================================
    # BAGIAN B, PREPROCESSING SETELAH SPLIT (dibungkus jadi sklearn objek)
    # ========================================================================

    def build_preprocessor(self) -> ColumnTransformer:
        """
        Membangun ColumnTransformer yang menjalankan 3 langkah (imputasi -> scaling ->
        encoding) HANYA berdasarkan statistik data training (saat .fit dipanggil).

        Empat jalur transformasi:
          - num_normal : impute MEAN   + StandardScaler  (distribusi ~normal)
          - num_skewed : impute MEDIAN + RobustScaler    (skewed / banyak outlier)
          - categorical: impute most_frequent + OneHotEncoder(handle_unknown='ignore')
          - loan       : passthrough (sudah biner 0/1, tidak perlu di-scale)
        """
        normal_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ])
        skewed_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ])
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        return ColumnTransformer(
            transformers=[
                ("num_normal", normal_pipe, NUM_NORMAL_COLS),
                ("num_skewed", skewed_pipe, NUM_SKEWED_COLS),
                ("categorical", categorical_pipe, CATEGORICAL_COLS),
                ("loan", "passthrough", LOAN_COLS),
            ],
            remainder="drop",  # kolom lain yang belum tertangani sengaja dibuang
        )
