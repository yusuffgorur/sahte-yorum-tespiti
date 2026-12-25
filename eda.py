"""Adım 1: Amazon Fake Reviews Dataset için Keşifsel Veri Analizi (EDA)."""
from pathlib import Path
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "fake_reviews_dataset.csv"
OUT_DIR = PROJECT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", str(text).lower())


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["text_"] = df["text_"].fillna("").astype(str)
    df["tokens"] = df["text_"].apply(tokenize)
    df["word_count"] = df["tokens"].apply(len)
    df["char_count"] = df["text_"].str.len()
    df["unique_words"] = df["tokens"].apply(lambda t: len(set(t)))
    df["ttr"] = np.where(df["word_count"] > 0, df["unique_words"] / df["word_count"], 0.0)
    df["excl_count"] = df["text_"].str.count("!")

    # VADER sentiment
    print("VADER duygu skorları hesaplanıyor (40.432 yorum)...")
    analyzer = SentimentIntensityAnalyzer()
    df["vader_compound"] = df["text_"].apply(lambda t: analyzer.polarity_scores(t)["compound"])

    # Save enriched EDA cache so subsequent scripts run faster
    eda_cache = OUT_DIR / "eda_features.csv"
    df[["category", "rating", "label", "word_count", "char_count", "unique_words", "ttr", "excl_count", "vader_compound"]].to_csv(
        eda_cache, index=False
    )

    print("\n=== GENEL ÖZET ===")
    print(f"Toplam yorum: {len(df):,}")
    print(f"Kategori sayısı: {df['category'].nunique()}")
    print("\nKategorilere göre dağılım:")
    print(df["category"].value_counts())

    print("\nSınıf (CG vs OR) bazında temel istatistikler:")
    summary = df.groupby("label")[["word_count", "char_count", "unique_words", "ttr", "rating", "vader_compound", "excl_count"]].agg(
        ["mean", "median", "std"]
    )
    print(summary.round(4).to_string())

    print("\nYıldız puanı dağılımı (label x rating):")
    print(pd.crosstab(df["rating"], df["label"]))

    # Find top bigrams/trigrams that appear much more frequently in CG than OR (on first 70% train split to avoid leakage)
    rng = np.random.default_rng(42)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    train_df = df.iloc[idx[: int(0.7 * len(df))]]

    cg_ngrams = Counter()
    or_ngrams = Counter()
    for label, toks in zip(train_df["label"], train_df["tokens"]):
        seen = set()
        for n in (2, 3):
            for i in range(len(toks) - n + 1):
                seen.add(" ".join(toks[i : i + n]))
        if label == "CG":
            cg_ngrams.update(seen)
        else:
            or_ngrams.update(seen)

    ratios = []
    for ng, c_cg in cg_ngrams.items():
        if c_cg >= 80:
            c_or = or_ngrams[ng]
            ratio = (c_cg + 1) / (c_or + 1)
            ratios.append((ratio, c_cg, c_or, ng))
    ratios.sort(reverse=True)
    print("\nCG'de OR'a göre en baskın 25 kalıp ifade (eğitim alt kümesi %70):")
    for ratio, c_cg, c_or, ng in ratios[:25]:
        print(f"  {ng:30s} | CG={c_cg:4d} | OR={c_or:4d} | oran={ratio:.2f}x")

    # ---- GRAFİKLER ----
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25

    # Grafik 1: Kategori ve Sınıf Dağılımı (Türkçe kategori adları)
    cat_tr_map = {
        "Kindle_Store_5": "E-Kitap (Kindle)",
        "Books_5": "Kitaplar",
        "Pet_Supplies_5": "Evcil Hayvan Ürünleri",
        "Home_and_Kitchen_5": "Ev ve Mutfak",
        "Electronics_5": "Elektronik",
        "Sports_and_Outdoors_5": "Spor ve Açık Hava",
        "Tools_and_Home_Improvement_5": "Yapı Market ve Aletler",
        "Clothing_Shoes_and_Jewelry_5": "Giyim, Ayakkabı ve Takı",
        "Toys_and_Games_5": "Oyuncak ve Oyun",
        "Movies_and_TV_5": "Film ve TV",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    cat_counts = df.groupby(["category", "label"]).size().unstack(fill_value=0)
    cat_counts.index = [cat_tr_map.get(c, c) for c in cat_counts.index]
    cat_counts.plot(kind="barh", ax=axes[0], color=["#e74c3c", "#2ecc71"])
    axes[0].set_title("Kategori Bazında Sahte (CG) vs Özgün (OR) Dağılımı")
    axes[0].set_xlabel("Yorum Sayısı")
    axes[0].set_ylabel("Ürün Kategorisi")
    axes[0].legend(["Sahte (CG)", "Özgün (OR)"])

    rating_counts = pd.crosstab(df["rating"], df["label"])
    rating_counts.plot(kind="bar", ax=axes[1], color=["#e74c3c", "#2ecc71"], rot=0)
    axes[1].set_title("Yıldız Puanı Dağılımı (Sahte vs Özgün)")
    axes[1].set_xlabel("Yıldız Puanı")
    axes[1].set_ylabel("Yorum Sayısı")
    axes[1].legend(["Sahte (CG)", "Özgün (OR)"])

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig1_veri_dagilimi.png", bbox_inches="tight")
    plt.close()

    # Grafik 2: Kelime Sayısı ve Sözcük Çeşitliliği (TTR) Dağılımı
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    bins_wc = np.linspace(0, 250, 40)
    axes[0].hist(df[df["label"] == "OR"]["word_count"], bins=bins_wc, alpha=0.6, label="Özgün (OR)", color="#2ecc71", density=True)
    axes[0].hist(df[df["label"] == "CG"]["word_count"], bins=bins_wc, alpha=0.6, label="Sahte (CG)", color="#e74c3c", density=True)
    axes[0].set_title("Kelime Sayısı Dağılımı (0–250 Kelime)")
    axes[0].set_xlabel("Kelime Sayısı")
    axes[0].set_ylabel("Yoğunluk")
    axes[0].legend()

    bins_ttr = np.linspace(0.2, 1.0, 35)
    axes[1].hist(df[df["label"] == "OR"]["ttr"], bins=bins_ttr, alpha=0.6, label="Özgün (OR)", color="#2ecc71", density=True)
    axes[1].hist(df[df["label"] == "CG"]["ttr"], bins=bins_ttr, alpha=0.6, label="Sahte (CG)", color="#e74c3c", density=True)
    axes[1].set_title("Sözcük Çeşitliliği Oranı (Benzersiz Kelime / Toplam Kelime)")
    axes[1].set_xlabel("Sözcük Çeşitliliği Oranı (TTR)")
    axes[1].set_ylabel("Yoğunluk")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_metin_ozellikleri.png", bbox_inches="tight")
    plt.close()

    # Grafik 3: Yıldız Puanı vs VADER Duygu Skoru
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    vader_by_rating = df.groupby(["rating", "label"])["vader_compound"].mean().unstack()
    vader_by_rating.plot(kind="bar", ax=ax, color=["#e74c3c", "#2ecc71"], rot=0)
    ax.set_title("Yıldız Puanına Göre Ortalama VADER Duygu Skoru (Sahte vs Özgün)")
    ax.set_xlabel("Yıldız Puanı")
    ax.set_ylabel("Ortalama VADER Duygu Skoru (-1 ile +1)")
    ax.legend(["Sahte (CG)", "Özgün (OR)"])
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig3_vader_puan_iliskisi.png", bbox_inches="tight")
    plt.close()

    print(f"\nEDA grafikleri kaydedildi: {OUT_DIR}")


if __name__ == "__main__":
    main()
