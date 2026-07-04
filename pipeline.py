"""
pipeline.py, ORKESTRATOR seluruh pipeline training (OOP)
=========================================================
Class `CreditScorePipeline` menyatukan keempat langkah sebelumnya menjadi satu
alur yang bisa dijalankan dengan satu perintah:  `python pipeline.py`

Alur (di method .run()):
    1. Ingestion      -> DataIngestion.ingest()
    2. Cleaning       -> Preprocessing.clean_data()  (sebelum split)
    3. Split + encode -> train_test_split + encode_target (XGBoost butuh target numerik)
    4. Train          -> 3 trainer (RandomForest, XGBoost, ExtraTrees) via inheritance
    5. Evaluate       -> Evaluation + logging ke MLflow
    6. Select         -> pilih model terbaik berdasarkan F1-Score
    7. Decision gate  -> approve hanya bila F1 >= THRESHOLD, lalu simpan .pkl

Output akhir: artifacts/credit_score_pipeline.pkl (dipakai inference & Streamlit).

Cara lihat hasil eksperimen di MLflow:
    jalankan `mlflow ui` di folder ini, buka http://127.0.0.1:5000
"""

from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from data_ingestion import DataIngestion
from evaluation import Evaluation
from preprocessing import Preprocessing, TARGET_COL
from train import ALL_TRAINERS

BASE_DIR = Path(__file__).parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Gerbang kualitas: model hanya "disetujui" untuk deployment bila F1 >= ambang ini.
# 0.70 dipilih karena di eksperimen notebook model-model terbaik mencapai ~0.7+.
F1_THRESHOLD = 0.70
EXPERIMENT_NAME = "Credit_Score_Classification"


class CreditScorePipeline:
    """Menjalankan end-to-end training pipeline dan menyimpan model terbaik."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.preprocessing = Preprocessing()
        self.evaluator = Evaluation(average="macro")
        self.results: dict = {}
        self.best_trainer = None

    def run(self):
        mlflow.set_experiment(EXPERIMENT_NAME)
        print("=" * 64)
        print("CREDIT SCORE TRAINING PIPELINE")
        print("=" * 64)

        # --- Step 1: Ingestion ---
        df = DataIngestion().ingest()

        # --- Step 2: Cleaning (sebelum split) ---
        df = self.preprocessing.clean_data(df)
        print(f"[CLEAN] Data setelah cleaning: {df.shape[0]} baris, {df.shape[1]} kolom")

        # --- Step 3: Split + encode target ---
        X = df.drop(columns=[TARGET_COL])
        y = self.preprocessing.encode_target(df[TARGET_COL])
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        print(f"[SPLIT] Train: {len(X_train)} | Test: {len(X_test)}")

        # --- Step 4 & 5: Train + Evaluate tiap model ---
        # preprocessor dibangun BARU untuk tiap model agar tiap pipeline punya
        # objek transformer sendiri (di-fit hanya pada data train model itu).
        for TrainerClass in ALL_TRAINERS:
            preprocessor = self.preprocessing.build_preprocessor()
            trainer = TrainerClass(preprocessor)
            print(f"\n[TRAIN] Melatih {trainer.name} ...")
            trainer.train(X_train, y_train)

            y_pred = trainer.predict(X_test)
            metrics = self.evaluator.evaluate(y_test, y_pred)
            self.evaluator.log_to_mlflow(trainer, metrics)

            self.results[trainer.name] = {"trainer": trainer, **metrics}

        # --- Step 6: Pilih model terbaik berdasarkan F1 ---
        self.best_trainer = max(self.results.values(), key=lambda r: r["f1"])["trainer"]
        best = self.results[self.best_trainer.name]
        print("\n" + "=" * 64)
        print(f"MODEL TERBAIK: {self.best_trainer.name} (F1={best['f1']:.4f})")
        print("=" * 64)

        # --- Step 7: Decision gate + simpan model ---
        self._decide_and_save(best["f1"])

        return self._summary()

    def _decide_and_save(self, best_f1: float):
        """Gerbang keputusan: simpan model hanya bila lolos ambang F1."""
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        if best_f1 >= F1_THRESHOLD:
            path = ARTIFACTS_DIR / "credit_score_pipeline.pkl"
            joblib.dump(self.best_trainer.pipeline, path)
            joblib.dump(self.best_trainer.pipeline, ARTIFACTS_DIR / "model.pkl")  # alias
            print(f"[APPROVED] F1={best_f1:.4f} >= {F1_THRESHOLD} -> model disimpan ke {path}")
        else:
            print(f"[REJECTED] F1={best_f1:.4f} < {F1_THRESHOLD} -> model TIDAK disimpan")

    def _summary(self) -> pd.DataFrame:
        rows = [
            {"model": name, "accuracy": r["accuracy"], "precision": r["precision"],
             "recall": r["recall"], "f1": r["f1"]}
            for name, r in self.results.items()
        ]
        summary = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
        print("\nRINGKASAN PERBANDINGAN MODEL:")
        print(summary.to_string(index=False))
        return summary


if __name__ == "__main__":
    CreditScorePipeline().run()
