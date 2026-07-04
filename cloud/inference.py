"""
cloud/inference.py, Entry point inferencing untuk AWS SageMaker
================================================================
SageMaker memanggil 4 fungsi ini sebagai "kontrak" inference:
    model_fn   - muat model dari disk (dipanggil sekali per container)
    input_fn   - parse body request   (dipanggil tiap request)
    predict_fn - jalankan prediksi      (dipanggil tiap request)
    output_fn  - serialisasi response   (dipanggil tiap request)

Ini versi cloud dari inference.py lokal, logikanya sama, hanya formatnya
disesuaikan dengan kontrak SageMaker (terima JSON, balikkan JSON).

Model yang dimuat = pipeline .pkl yang SAMA dengan hasil pipeline lokal
(scaling/encoding/imputasi sudah ter-enkapsulasi di dalamnya). Jadi input
cukup berupa kolom-kolom HASIL cleaning (16 numerik + 3 kategorikal + 8 loan).
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import sklearn

JSON_CONTENT_TYPE = "application/json"

# Urutan kelas harus SAMA dengan TARGET_MAP saat training (Poor=0, Standard=1, Good=2)
CLASS_NAMES = ["Poor", "Standard", "Good"]


def model_fn(model_dir: str):
    """Muat pipeline sklearn dari model.tar.gz yang sudah diekstrak SageMaker."""
    # Print ini nongol di CloudWatch Logs: bukti versi sklearn container = versi training (1.2.2).
    print(f"[model_fn] scikit-learn {sklearn.__version__}, memuat credit_score_pipeline.pkl")
    pipeline = joblib.load(os.path.join(model_dir, "credit_score_pipeline.pkl"))
    # Model dilatih dengan n_jobs=-1 (lihat train.py); paksa jadi 1 di sini supaya
    # predict_proba tidak spawn worker paralel lewat joblib/loky. Di container
    # SageMaker (resource terbatas), prediksi paralel begini memicu
    # "TypeError: Cannot convert numpy.ndarray to numpy.ndarray" saat invoke.
    classifier = pipeline.named_steps.get("classifier")
    if classifier is not None and hasattr(classifier, "n_jobs"):
        classifier.n_jobs = 1
    return pipeline


def input_fn(request_body, request_content_type: str) -> pd.DataFrame:
    """
    Parse body request -> DataFrame.
    Format JSON yang diterima:
        {"instances": [ {<nama_fitur>: <nilai>, ...}, ... ]}
    Pakai dict (records) supaya nama kolom kategorikal & loan tetap jelas.
    """
    if request_content_type == JSON_CONTENT_TYPE:
        payload = json.loads(request_body)
        return pd.DataFrame(payload["instances"])
    raise ValueError(f"Content type tidak didukung: {request_content_type}")


def predict_fn(input_data: pd.DataFrame, pipeline) -> dict:
    """Jalankan inferensi. Kembalikan probabilitas, id kelas, dan label."""
    probs = pipeline.predict_proba(input_data)
    class_ids = np.argmax(probs, axis=1)
    labels = [CLASS_NAMES[int(i)] for i in class_ids]
    return {
        "probabilities": probs.tolist(),
        "predictions": class_ids.tolist(),
        "labels": labels,
    }


def output_fn(prediction: dict, accept_content_type: str):
    """Serialisasi hasil prediksi jadi JSON untuk dikirim balik ke client."""
    if accept_content_type == JSON_CONTENT_TYPE:
        return json.dumps(prediction), JSON_CONTENT_TYPE
    raise ValueError(f"Accept type tidak didukung: {accept_content_type}")
