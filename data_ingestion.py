"""
data_ingestion.py, Tahap 1 dari pipeline (OOP)
================================================
Tugas file ini cuma satu: MEMASUKKAN (ingest) data mentah ke pipeline
dengan cara yang AMAN dan TERVALIDASI.

Kenapa di-OOP-kan (pakai class, bukan function biasa)?
    Soal UTS/Project minta pipeline berbasis OOP. Setiap langkah pipeline
    (ingestion, preprocessing, training, evaluation) kita bungkus jadi class
    supaya tiap langkah bisa punya atribut & method sendiri, gampang dimodifikasi,
    dan bisa dipakai ulang/di-inherit tanpa nyari-nyari kode di tempat lain.

Kenapa ada langkah ingestion terpisah?
    Di dunia nyata data datang terus-menerus. Sebelum data dipakai training,
    kita harus pastikan dulu: filenya ada, isinya tidak kosong, lalu kita
    simpan salinan tervalidasi ke folder `ingested/`. Kalau DataFrame kosong,
    pipeline HARUS berhenti (assert), percuma melatih model tanpa data.
"""

from pathlib import Path

import pandas as pd

# Semua path dihitung relatif terhadap lokasi file ini, supaya pipeline
# tetap jalan walau dipanggil dari folder kerja (working directory) mana pun.
BASE_DIR = Path(__file__).parent
INGESTED_DIR = BASE_DIR / "ingested"


class DataIngestion:
    """Membaca data mentah, memvalidasi, dan menyimpannya ke folder ingested/."""

    def __init__(self, input_file: str = "data_C.csv", output_name: str = "data_C_ingested.csv"):
        # --- ATRIBUT objek ---
        # Atribut = "ciri/identitas" yang melekat pada objek DataIngestion.
        # Di sini kita simpan di mana file input dan ke mana hasil ingest ditulis.
        self.input_path = BASE_DIR / input_file
        self.output_path = INGESTED_DIR / output_name

    def ingest(self) -> pd.DataFrame:
        """
        METHOD utama: baca CSV -> validasi tidak kosong -> simpan -> kembalikan DataFrame.

        Return value-nya berupa DataFrame, jadi langkah pipeline berikutnya
        (preprocessing) bisa langsung menerima output method ini.
        """
        # Pastikan folder tujuan ada (kalau belum, dibuat).
        INGESTED_DIR.mkdir(parents=True, exist_ok=True)

        print(f"[INGEST] Membaca data dari: {self.input_path}")
        df = pd.read_csv(self.input_path)

        # GERBANG KEAMANAN: kalau data kosong, hentikan pipeline.
        # `assert` akan melempar error dan menghentikan eksekusi bila kondisinya False.
        assert not df.empty, "Dataset kosong! Pipeline dihentikan."

        # Simpan salinan tervalidasi. Artinya: data di folder ingested/
        # sudah dijamin ada isinya dan siap diproses langkah selanjutnya.
        df.to_csv(self.output_path, index=False)
        print(f"[INGEST] OK, {df.shape[0]} baris, {df.shape[1]} kolom -> {self.output_path}")

        return df


if __name__ == "__main__":
    # Bisa dijalankan sendiri untuk tes: `python data_ingestion.py`
    DataIngestion().ingest()
