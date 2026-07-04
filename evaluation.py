"""
evaluation.py, Tahap 4 dari pipeline (OOP)
============================================
Class `Evaluation` bertugas menghitung metrik performa tiap model dan
mencatatnya ke MLflow.

Kenapa metrik utamanya F1-Score (macro), bukan Accuracy?
    Target kita IMBALANCED: Standard (~53%) >> Poor (~29%) >> Good (~18%).
    Accuracy bisa menipu, model yang asal menebak "Standard" untuk semua data
    sudah dapat akurasi ~53% padahal tidak berguna untuk kelas Good/Poor.
    F1-Score menggabungkan Precision & Recall, dan versi 'macro' merata-ratakan
    F1 tiap kelas dengan bobot sama -> kelas minoritas tetap diperhitungkan.

Kenapa pakai MLflow?
    Soal minta eksperimen "tercatat dan termonitor". MLflow menyimpan:
    parameter, metrik evaluasi (accuracy/precision/recall/f1), dan model itu
    sendiri untuk tiap run, sehingga kita bisa membandingkan & memilih model
    terbaik lewat MLflow UI (`mlflow ui`).
"""

import mlflow
import mlflow.sklearn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


class Evaluation:
    """Menghitung metrik klasifikasi dan melakukan logging ke MLflow."""

    def __init__(self, average: str = "macro"):
        # 'macro' = rata-rata tiap kelas dengan bobot sama (adil untuk kelas minoritas).
        self.average = average

    def evaluate(self, y_true, y_pred) -> dict:
        """Hitung 4 metrik standar. Return dict supaya gampang di-log & dibandingkan."""
        return {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": round(precision_score(y_true, y_pred, average=self.average, zero_division=0), 4),
            "recall": round(recall_score(y_true, y_pred, average=self.average, zero_division=0), 4),
            "f1": round(f1_score(y_true, y_pred, average=self.average, zero_division=0), 4),
        }

    def log_to_mlflow(self, trainer, metrics: dict) -> str:
        """
        Catat satu run ke MLflow: parameter model, metrik evaluasi, dan model.
        Mengembalikan run_id supaya bisa dilacak balik.
        """
        with mlflow.start_run(run_name=trainer.name) as run:
            mlflow.log_param("model_type", trainer.name)
            # Catat hyperparameter aktual model
            mlflow.log_params(trainer.pipeline.named_steps["classifier"].get_params())
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                trainer.pipeline,
                artifact_path="model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "xgboost.core.Booster",
                    "xgboost.sklearn.XGBClassifier",
                    # tipe internal ColumnTransformer di sklearn versi tertentu
                    # (mis. 1.5.x di SageMaker); tanpa ini log_model bisa gagal
                    # dengan UntrustedTypesFoundException.
                    "sklearn.compose._column_transformer._RemainderColsList",
                ],
            )
            trainer.run_id = run.info.run_id
            print(
                f"[EVAL] {trainer.name:<13} "
                f"acc={metrics['accuracy']:.4f} | prec={metrics['precision']:.4f} | "
                f"rec={metrics['recall']:.4f} | F1={metrics['f1']:.4f}"
            )
        return trainer.run_id
