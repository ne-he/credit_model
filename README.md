# Credit Score Classification, Pipeline ML + Deployment (Lokal & Cloud)

Project klasifikasi credit score nasabah (Poor / Standard / Good) yang saya bawa
dari eksperimen sampai ke deployment. Alurnya:
**eksplorasi di notebook -> pipeline OOP + MLflow -> deploy lokal (Streamlit) -> deploy cloud (AWS SageMaker)**.

- **Live demo:** https://creditnemi.streamlit.app/
- **Model terbaik:** Random Forest, F1-macro sekitar 0.71 (dari perbandingan 5 model + tuning)
- **Stack:** Python, pandas, scikit-learn, XGBoost, MLflow, Streamlit, FastAPI, AWS (SageMaker/EC2/S3) + boto3

## Yang saya kerjakan
- EDA + eksperimen 5 model + hyperparameter tuning (notebook).
- Pipeline OOP yang bisa dijalankan sekali perintah: ingestion -> cleaning -> training
  (pakai inheritance: 1 base class + 3 model) -> evaluasi + logging MLflow -> pilih model
  terbaik -> simpan `.pkl` (hanya kalau lolos ambang F1).
- Deploy lokal: Streamlit (UI web) dan FastAPI (API + Swagger) yang memuat model `.pkl` langsung.
- Deploy cloud: model dihosting sebagai endpoint SageMaker, UI Streamlit-nya jalan di EC2
  dan memanggil endpoint lewat boto3. Catatan debugging lengkapnya ada di `cloud/`.

## Struktur Folder
```
credit_score_deployment/
├── requirements.txt               # dependency (samakan versi sklearn/numpy saat deploy!)
│
├── 01_eksplorasi_modeling.ipynb   # [A] EDA + eksperimen 5 model + tuning
│
├── data_ingestion.py              # [B] Tahap 1: ingest + validasi        (class DataIngestion)
├── preprocessing.py               # [B] Tahap 2: cleaning + ColumnTransformer (class Preprocessing)
├── train.py                       # [B] Tahap 3: base ModelTrainer + 3 child (INHERITANCE)
├── evaluation.py                  # [B] Tahap 4: metrik + logging MLflow   (class Evaluation)
├── pipeline.py                    # [B] Orkestrator end-to-end            (class CreditScorePipeline)
│
├── inference.py                   # [C] kode inferencing lokal
├── app_streamlit.py               # [C] UI web lokal (Streamlit + GitHub -> Streamlit Cloud)
├── app_fastapi.py                 # [C] API lokal (FastAPI + Swagger), alternatif
│
├── artifacts/                     # model .pkl hasil pipeline
│
└── cloud/                         # versi AWS
    ├── deploy_endpoint.ipynb      #   deploy model ke SageMaker endpoint
    ├── inference.py               #   kontrak inference SageMaker (model_fn/input_fn/...)
    ├── app_streamlit.py           #   Streamlit yang memanggil endpoint (jalan di EC2)
    ├── requirements.txt
    ├── README_AWS.md              #   panduan deploy cloud
    └── SAGEMAKER_DEBUG_LOG.md     #   catatan debugging (error + fix yang saya lalui)
```

## Dataset
Pakai dataset publik **Credit Score Classification** (Kaggle):
https://www.kaggle.com/datasets/parisrohan/credit-score-classification

File `data_C.csv` sengaja **tidak** ikut di-commit ke repo, dua alasan: ukurannya besar
dan ada kolom `Name`/`SSN` (nilainya sintetis, tapi mendingan tidak dipublikasikan mentah).
Kalau mau menjalankan ulang: download dari Kaggle, taruh di root project dengan nama `data_C.csv`.

## Jalanin Lokal
```bash
pip install -r requirements.txt

# 1. Eksperimen (buka di Jupyter)
jupyter notebook 01_eksplorasi_modeling.ipynb

# 2. Jalankan pipeline training (ingest -> clean -> train 3 model -> pilih terbaik -> simpan .pkl)
python pipeline.py

# 3. Lihat eksperimen di MLflow UI
mlflow ui          # buka http://127.0.0.1:5000

# 4. Web app lokal (Streamlit)
python -m streamlit run app_streamlit.py

# 4b. atau API (FastAPI + Swagger)
uvicorn app_fastapi:app --reload    # buka http://127.0.0.1:8000/docs
```

## Deploy Lokal (Streamlit Community Cloud)
Push repo ke GitHub, buka https://share.streamlit.io -> Create app -> pilih repo & branch,
main file path `app_streamlit.py`. Yang penting: versi `scikit-learn` & `numpy` di
`requirements.txt` harus sama dengan versi saat training, kalau beda file `.pkl` bisa gagal di-load.

## Deploy Cloud (AWS)
Langkah lengkap ada di [`cloud/README_AWS.md`](cloud/README_AWS.md). Ringkasnya: bungkus
`artifacts/credit_score_pipeline.pkl` + `cloud/inference.py` jadi `model.tar.gz` -> upload S3
-> deploy jadi endpoint SageMaker -> jalankan `cloud/app_streamlit.py` di EC2 buat UI publik.
Matikan endpoint/EC2/notebook setelah selesai (semuanya makan biaya).

## Catatan Teknis
- **Notebook vs Pipeline:** notebook boleh buang baris jelek demi eksperimen; pipeline tidak
  membuang baris (di produksi semua data harus terproses).
- **Kenapa F1-macro:** target imbalanced (Standard ~53%), jadi accuracy menyesatkan.
- **Kenapa tree-based:** robust terhadap outlier (data penuh outlier ekstrem).
- **handle_unknown='ignore':** biar kategori baru di produksi tidak bikin pipeline error.
- **Versi library dikunci:** waktu deploy (lokal maupun SageMaker) versi sklearn/numpy harus
  sama persis dengan saat training, kalau tidak `.pkl`-nya bisa gagal dibaca.
