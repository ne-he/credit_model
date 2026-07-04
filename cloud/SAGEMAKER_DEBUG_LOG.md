# Catatan Debugging AWS SageMaker (Soal 2a & 2b)

Log pribadi selama ngerjain deployment cloud. Kutulis supaya kalau error yang mirip muncul
lagi aku tidak muter di masalah yang sama, dan supaya alur reasoningnya kebaca lagi waktu
bikin video penjelasan.

## Kesimpulan akhir (baca ini dulu)

Aturan yang akhirnya kupegang: **versi scikit-learn harus SAMA PERSIS di tiga tempat.**

1. Env training di SageMaker (`py39train`, Python 3.9): sklearn **1.2.2**
2. Kernel notebook deploy (`conda_python3`): sklearn **1.2.2** (dipasang Sel 0 `deploy_endpoint.ipynb`)
3. Container endpoint (base image `1.2-1` = sklearn 1.2.1): dinaikkan ke **1.2.2** lewat `code/requirements.txt`

Kenapa 1.2.2 dan bukan versi lain: container SKLearn resmi AWS paling tinggi cuma `1.2-1`.
Jadi bukan container yang dipaksa naik ke versi training, tapi training yang turun ngikutin
container. Dan isi `code/requirements.txt` untuk container CUKUP satu baris
`scikit-learn==1.2.2`. numpy/scipy/pandas JANGAN dipin di container, pakai bawaan image;
nge-pin paket compiled di situ terbukti malah memunculkan error baru karena paket bawaan
container ketimpa versi yang tidak sinkron.

## Environment (fakta yang gampang kelupaan)

- Notebook instance: `credit-score-nb`, ml.t3.medium, role LabRole (AWS Academy Learner Lab).
- Env conda TERPISAH-PISAH: Terminal = `JupyterSystemEnv`, kernel notebook = `conda_python3`,
  training = `py39train`. Install lewat Terminal TIDAK otomatis kepake di kernel notebook,
  makanya notebook install dari dalam cell pakai `{sys.executable}`.
- `/tmp` cuma ~1.9GB (tmpfs), gampang penuh saat pip install; alihkan TMPDIR dan
  `--cache-dir` pip ke `/home/ec2-user/SageMaker` (volume data yang lega).
- Ada 2 file `inference.py`: root project (buat lokal) vs `cloud/` (kontrak 4 fungsi
  SageMaker). Yang dipakai endpoint = versi `cloud/`.
- Ada 3 requirements yang fungsinya beda: `requirements_sagemaker.txt` (training di
  `py39train`), `code/requirements.txt` (ditulis otomatis Sel 5, dipasang DI DALAM container
  endpoint), `cloud/requirements.txt` (EC2 Streamlit, cuma streamlit/boto3/pandas karena
  app cloud tidak load .pkl, dia manggil endpoint lewat boto3).

## Timeline error dan fixnya (urut kejadian)

1. Upload folder gagal di Jupyter: memang tidak bisa, upload per file.
2. "Could not open requirements file": salah folder, file ada di `/home/ec2-user/SageMaker/`.
3. `scikit-learn==1.8.0` (versi laptop) tidak tersedia buat Python di SageMaker: harus turun versi.
4. ResolutionImpossible numpy vs pandas: kombinasi final yang jalan ada di `requirements_sagemaker.txt`.
5. skops `UntrustedTypesFoundException` untuk `_RemainderColsList`: tambah ke whitelist
   `skops_trusted_types` di `evaluation.py`.
6. `AttributeError: __sklearn_tags__`: sklearn 1.6 belum cocok dengan xgboost 2.0.0, turun ke 1.5.x
   (belakangan turun lagi ke 1.2.2, alasannya di bagian kesimpulan atas).
7. `ModuleNotFoundError: inference` / `joblib` di notebook: file belum keupload, dan install
   harus dari dalam cell pakai `{sys.executable}`, bukan dari Terminal.
8. `Errno 28 No space left` (2x): hapus env conda R + pytorch yang tidak kepake (lega ~11.5GB),
   lalu redirect TMPDIR/cache pip ke volume data.
9. `No module named 'numpy._core'` saat load .pkl: file `model/` ternyata stale dari attempt
   lama (dibuat numpy 2.x). Fix permanen: Sel 2 notebook selalu overwrite `model/` dari
   `artifacts/` terbaru sebelum packaging.
10. Deploy kelihatan stuck lebih dari 15 menit: normal di Learner Lab, bisa 20-25 menit.
    Cek statusnya langsung di Console (SageMaker > Endpoints), jangan panik duluan.
11. Endpoint Failed + `No module named 'numpy._core._internal'`: waktu itu `code/requirements.txt`
    nge-pin numpy, akibatnya pip di container ikut ganti scipy ke versi yang tidak sinkron.
    Sempat kutambal dengan ikut nge-pin scipy, tapi pelajaran sebenarnya: JANGAN pin
    numpy/scipy di container sama sekali, cukup sklearn.
12. Invoke 500 + traceback `_tree.pyx _get_value_ndarray, TypeError: Cannot convert
    numpy.ndarray to numpy.ndarray`. Ternyata dua penyebab numpuk:
    a. RandomForest dilatih `n_jobs=-1`, jadi `predict_proba` nyoba paralel di container
       yang resource-nya kecil. Fix: `classifier.n_jobs = 1` di `model_fn`
       (`cloud/inference.py`). Terbukti kepake: loky hilang dari traceback berikutnya.
    b. Masih error yang sama setelah itu: tumpukan paket compiled hasil pip menimpa bawaan
       container. Sempat kukira penyebabnya beda versi Python (3.10 vs 3.9), makanya kubuat
       env `py39train` (Python 3.9, sama dengan container). Env ini tetap kupakai sampai
       akhir karena bikin cerita versinya rapi: training dan container sama-sama Python 3.9.
13. Setelah model diturunkan ke sklearn 1.2.2, errornya GANTI jadi `ValueError: node array
    from the pickle has an incompatible dtype` (expected 8 fields, ada `missing_go_to_left`;
    got 7 fields). Ini petunjuk paling jelas sepanjang debugging: field itu baru ada di
    sklearn 1.3+, artinya container masih jalan sklearn 1.5.2 (dari isi `code/requirements.txt`
    yang lama) sementara model sudah 1.2.2. Fix final: `code/requirements.txt` diganti jadi
    satu baris `scikit-learn==1.2.2`, plus Sel 0 dan guard versi di Sel 1 disamakan ke 1.2.2.
14. `ValidationException: already existing endpoint configuration`: lupa jalanin sel cleanup
    (Sel 4) sebelum deploy ulang.
15. `ModelError` dari boto3 itu SELALU HTML 500 generik, bukan error asli. Traceback asli cuma
    ada di CloudWatch Logs (`/aws/sagemaker/Endpoints/credit-score-endpoint`), filter kata
    "Traceback". Baris `/ping 200` itu cuma health check, bukan error.

## Pelajaran

1. Pickle/joblib itu kontrak versi: environment training dan serving harus pakai versi
   library yang sama persis, bukan sekadar "sama-sama 1.x".
2. Di container endpoint, ubah sesedikit mungkin: pin cuma yang benar-benar perlu (sklearn),
   sisanya pakai bawaan image.
3. `n_jobs=-1` aman buat training, bahaya buat serving di container kecil.
4. Endpoint tidak hot-reload: tiap ganti `inference.py` atau `code/requirements.txt`,
   wajib cleanup (Sel 4) lalu deploy ulang (Sel 5).
5. Traceback asli selalu dicari di CloudWatch, jangan puas sama pesan error boto3.
6. /tmp kecil, env conda pisah-pisah, upload harus per file: kebiasaan kecil khas SageMaker
   yang harus diinget biar tidak buang waktu.
