"""Kaggle üzerinden Amazon Fake Reviews Dataset (mexwell/fake-reviews-dataset) indirme betiği."""
from pathlib import Path
import shutil
import kagglehub
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
TARGET_CSV = DATA_DIR / "fake_reviews_dataset.csv"


def main() -> None:
    print("Kaggle'dan 'mexwell/fake-reviews-dataset' indiriliyor...")
    downloaded_dir = Path(kagglehub.dataset_download("mexwell/fake-reviews-dataset"))
    print(f"İndirme klasörü: {downloaded_dir}")

    csv_files = list(downloaded_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"İndirilen klasörde CSV dosyası bulunamadı: {downloaded_dir}")

    source_csv = csv_files[0]
    shutil.copy2(source_csv, TARGET_CSV)
    print(f"Veri seti kopyalandı: {TARGET_CSV}")

    df = pd.read_csv(TARGET_CSV)
    print(f"\nToplam satır: {len(df):,}")
    print(f"Sütunlar: {list(df.columns)}")
    print("\nEksik değerler:")
    print(df.isna().sum())
    print("\nEtiket dağılımı (label):")
    print(df["label"].value_counts())
    print("\nİlk 3 satır:")
    print(df.head(3))


if __name__ == "__main__":
    main()
