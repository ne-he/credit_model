# Deployment Cloud (AWS), Panduan Singkat

Panduan langkah demi langkah memindahkan model dari deployment lokal ke AWS:
pipeline dijalankan ulang di lingkungan cloud, model dihosting sebagai endpoint,
dan UI-nya jalan di EC2.

## Arsitektur
Alurnya begini: model .pkl hasil pipeline lokal di-upload ke S3, lalu SageMaker deploy
model itu jadi endpoint (dengan bantuan inference.py yang berisi model_fn/input_fn/
predict_fn/output_fn). Terakhir, EC2 menjalankan Streamlit yang manggil endpoint itu
lewat boto3 (invoke_endpoint), dan hasilnya ditampilkan di UI publik.

- **S3**: penyimpanan model (`model.tar.gz`)
- **SageMaker**: hosting endpoint model (real-time inference)
- **EC2**: hosting Streamlit (UI publik yang memanggil endpoint)

## Langkah
### A. Pipeline cloud (Soal 2a)
Per arahan dosen, pipeline tidak dibangun ulang penuh berbasis S3 (tidak semua akun lab
bisa akses fitur tertentu). Cukup **import pipeline yang sudah dibuat lokal** ke SageMaker
Notebook Instance dan jalankan di sana. Tunjukkan di video bahwa pipeline berjalan di lingkungan cloud.

PENTING: training dijalankan di env conda terpisah **`py39train`** (Python 3.9, scikit-learn 1.2.2),
supaya versi model SAMA PERSIS dengan container endpoint SageMaker (container SKLearn resmi
paling tinggi cuma `1.2-1` = sklearn 1.2.x). Install dependency pakai **`requirements_sagemaker.txt`**
(bukan requirements.txt lokal). Dari Terminal Jupyter:
```
conda create -n py39train python=3.9 -y
conda activate py39train
cd ~/SageMaker
pip install -r requirements_sagemaker.txt
python pipeline.py
```

### B. Deploy endpoint (Soal 2b)
1. Buat **SageMaker Notebook Instance** (kalau belum, atau pakai yang Soal 2a).
2. Upload ke folder yang sama dengan hasil 2a: `cloud/inference.py` (BUKAN inference.py root)
   dan `cloud/deploy_endpoint.ipynb`. Model .pkl otomatis diambil dari `artifacts/` hasil 2a.
3. Jalankan `deploy_endpoint.ipynb` **berurutan** (kernel `conda_python3`):
   - sel install library kernel (sekali per sesi; sklearn dipin **1.2.2**, sama persis
     dengan env training `py39train` dan container endpoint), lalu Restart Kernel
   - refresh `model/` dari `artifacts/` (anti file .pkl basi)
   - bungkus model -> upload ke S3
   - smoke-check `model_fn`/`predict_fn` (kalau di sini bersih tanpa warning, endpoint hampir pasti aman)
   - deploy endpoint (`ml.m5.large`; container di-pin `scikit-learn==1.2.2` lewat
     `code/requirements.txt`; numpy/scipy bawaan container SENGAJA tidak dipin)
   - smoke test `invoke_endpoint`
4. Setup **EC2** (Amazon Linux):
   - Launch instance. Kalau dropdown "IAM instance profile" kosong saat launch, lanjut saja
     tanpa role dulu, nanti dipasang sesudah instance jalan (lihat poin berikut) - dropdown
     kosong itu bug umum AWS Academy Lab, bukan berarti role-nya tidak ada.
   - Setelah instance running: EC2 Console -> pilih instance -> **Actions -> Security ->
     Modify IAM role** -> pilih `LabInstanceProfile` -> Update. Ini bisa dipasang belakangan
     tanpa perlu relaunch instance.
   - Buat folder KHUSUS untuk app cloud supaya tidak ketimpa/ketuker sama file lokal,
     lalu upload HANYA 2 file ini ke folder itu:
     ```
     mkdir ~/cloud_app
     scp -i key.pem cloud/app_streamlit.py ec2-user@<EC2_IP>:~/cloud_app/
     scp -i key.pem cloud/requirements.txt ec2-user@<EC2_IP>:~/cloud_app/
     ```
     JANGAN upload folder project lokal (root) ke EC2 secara utuh - root punya file
     `app_streamlit.py` DAN `preprocessing.py` DAN folder `artifacts/` dengan nama yang
     sama/mirip, dan kalau ketercampur, Streamlit bisa salah load file lokal (butuh
     `artifacts/credit_score_pipeline.pkl` + `preprocessing.py`, yang memang TIDAK ADA
     di EC2) alih-alih file `cloud/app_streamlit.py` yang benar (hanya butuh boto3,
     tidak butuh model/pkl sama sekali karena manggil endpoint).
   - Install & jalankan dari folder itu saja:
     ```
     cd ~/cloud_app
     pip install -r requirements.txt
     ENDPOINT_NAME=credit-score-endpoint python -m streamlit run app_streamlit.py --server.port 8501 --server.address 0.0.0.0
     ```
   - Cek cepat file yang jalan benar: buka `http://<EC2_PUBLIC_IP>:8501`, judul halaman
     HARUS "Credit Score Classifier (AWS SageMaker)" dan ada caption "Endpoint: ... | Region: ...".
     Kalau judulnya cuma "Credit Score Classifier" tanpa "(AWS SageMaker)", berarti file
     yang jalan masih versi lokal yang salah - hentikan (Ctrl+C), cek ulang isi folder
     `~/cloud_app`, pastikan isinya persis `cloud/app_streamlit.py`.
5. Buka Security Group: Inbound rule tambahkan port 8501 (Custom TCP, source 0.0.0.0/0) ->
   akses `http://<EC2_PUBLIC_IP>:8501` (URL publik).
6. Tes 3 test case (Poor / Standard / Good), screenshot.

## ⚠️ Biaya (PENTING)
Yang makan kredit: **endpoint**, **EC2**, **S3**, dan **menyimpan notebook SageMaker**.
Setelah selesai/ambil screenshot:
- `delete_endpoint` + `delete_endpoint_config` (sel terakhir notebook)
- **Stop/terminate EC2**
- Hapus objek S3
- **Stop SageMaker Notebook Instance** (ini sering terlupa & makan biaya signifikan)

Kerjakan cepat dalam satu sesi, jangan tinggalkan resource menyala.
