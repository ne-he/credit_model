"""
train.py, Tahap 3 dari pipeline (OOP dengan INHERITANCE)
=========================================================
Di sinilah konsep OOP paling menonjol. Kita membuat:

  1. BASE CLASS abstrak `ModelTrainer`
     Menyimpan atribut & perilaku yang DIMILIKI SEMUA model (preprocessor,
     pipeline, run_id; cara build pipeline, train, predict). Punya satu
     ABSTRACT METHOD `build_model()`, kerangka yang WAJIB diisi tiap anak.

  2. TIGA CHILD CLASS (inheritance dari ModelTrainer):
        - RandomForestTrainer
        - XGBoostTrainer
        - ExtraTreesTrainer
     Tiap anak hanya perlu mendefinisikan `build_model()` (model + hyperparameter
     khasnya). Semua perilaku umum diwarisi dari parent lewat `super()`.

Kenapa pakai inheritance/abstract, bukan 3 fungsi terpisah?
    - Tidak ada kode duplikat: build pipeline, train, predict ditulis SEKALI di parent.
    - Abstract method MEMAKSA tiap anak punya build_model(), kalau lupa, Python
      langsung error saat objek dibuat. Ini mengunci kontrak antar-developer.
    - Menambah model baru = cukup bikin satu child baru, parent tidak perlu diubah.

Kenapa hyperparameter di-HARDCODE di sini (bukan tuning lagi)?
    Hyperparameter terbaik sudah ditemukan lewat tuning di notebook eksperimen.
    Pipeline mengutamakan KECEPATAN retraining, jadi kita pakai langsung angka
    yang sudah terbukti, tanpa mengulang tuning yang makan waktu.
"""

from abc import ABC, abstractmethod

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

RANDOM_STATE = 42


class ModelTrainer(ABC):
    """
    BASE CLASS abstrak (parent) untuk semua trainer model.
    `ABC` = Abstract Base Class -> class ini tidak boleh di-instansiasi langsung,
    hanya boleh diwarisi.
    """

    def __init__(self, preprocessor, name: str):
        # --- ATRIBUT yang dimiliki SEMUA model ---
        self.preprocessor = preprocessor  # ColumnTransformer dari Preprocessing
        self.name = name                  # nama model (untuk logging/MLflow)
        self.pipeline: Pipeline | None = None
        self.run_id: str | None = None

    @abstractmethod
    def build_model(self):
        """
        ABSTRACT METHOD: tidak ada isinya di parent. Tiap CHILD WAJIB
        mengimplementasikan method ini dan mengembalikan objek model sklearn-nya.
        """
        raise NotImplementedError

    def build_pipeline(self) -> Pipeline:
        """
        Perilaku UMUM (sama untuk semua model): gabungkan preprocessor + model
        jadi satu sklearn Pipeline. Diwarisi semua anak, ditulis sekali di sini.
        """
        self.pipeline = Pipeline([
            ("preprocessor", self.preprocessor),
            ("classifier", self.build_model()),  # build_model() dipanggil dari child
        ])
        return self.pipeline

    def train(self, X_train, y_train) -> Pipeline:
        """Latih pipeline. Sama untuk semua model -> cukup di parent."""
        if self.pipeline is None:
            self.build_pipeline()
        self.pipeline.fit(X_train, y_train)
        return self.pipeline

    def predict(self, X):
        """Prediksi memakai pipeline yang sudah dilatih."""
        return self.pipeline.predict(X)


class RandomForestTrainer(ModelTrainer):
    """CHILD 1, Random Forest. Robust terhadap outlier (cocok untuk data ini)."""

    def __init__(self, preprocessor):
        super().__init__(preprocessor, name="RandomForest")  # warisi atribut parent

    def build_model(self):
        # Hyperparameter dari hasil tuning di notebook.
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )


class XGBoostTrainer(ModelTrainer):
    """CHILD 2, XGBoost. Butuh target numerik (sudah di-encode di preprocessing)."""

    def __init__(self, preprocessor):
        super().__init__(preprocessor, name="XGBoost")

    def build_model(self):
        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="mlogloss",
        )


class ExtraTreesTrainer(ModelTrainer):
    """CHILD 3, Extra Trees. Mirip Random Forest, split lebih acak -> lebih cepat."""

    def __init__(self, preprocessor):
        super().__init__(preprocessor, name="ExtraTrees")

    def build_model(self):
        return ExtraTreesClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )


# Daftar trainer yang dipakai pipeline (TOP-3 dari eksperimen notebook).
# Gradient Boosting & Decision Tree dibuang karena di eksperimen performanya
# kalah, dan demi kecepatan pipeline kita cukup membandingkan 3 model terbaik.
ALL_TRAINERS = [RandomForestTrainer, XGBoostTrainer, ExtraTreesTrainer]
