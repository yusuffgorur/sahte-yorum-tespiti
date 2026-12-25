"""Adım 2 ve 3: Kural Tabanlı Risk Motoru Deneyi, Grid Search Kalibrasyonu ve Doğrulama.

İki aşamalı değerlendirme yapar (70% Eğitim / 30% Test, stratified split):
  - Model A (Başlangıç / Öneri Varsayılanı): Sabit ağırlıklar (%30 / %35 / %35), eşik=50,
    yalnızca elle tanımlı genel kalıp övgü sözlüğü.
  - Model B (Risk Yönetimi B Planı): Eğitim kümesinden çıkarılan şablon sözlüğü +
    eğitim kümesinde Grid Search ile optimize edilmiş ağırlık ve karar eşiği.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from risk_engine import FakeReviewRiskEngine, build_template_lexicon, tokenize

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "fake_reviews_dataset.csv"
EDA_CACHE = PROJECT_DIR / "outputs" / "eda_features.csv"
OUT_DIR = PROJECT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_rule_matrix(
    engine: FakeReviewRiskEngine,
    texts: list[str],
    ratings: np.ndarray,
    vaders: np.ndarray,
) -> np.ndarray:
    """Her yorum için [r1, r2, r3] kural puanlarını (0-100) hesaplar."""
    n = len(texts)
    scores = np.zeros((n, 3), dtype=np.float64)
    for i, (text, rating, vader) in enumerate(zip(texts, ratings, vaders)):
        toks = tokenize(text)
        r1, _ = engine.score_information_density(text, toks)
        r2, _ = engine.score_cliche_templates(text, toks)
        r3, _ = engine.score_sentiment_mismatch(text, float(rating), float(vader))
        scores[i, 0] = r1
        scores[i, 1] = r2
        scores[i, 2] = r3
    return scores


def evaluate_predictions(y_true: np.ndarray, total_scores: np.ndarray, threshold: float) -> dict:
    y_pred = (total_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, total_scores)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cm": cm,
    }


def grid_search_weights(
    rule_matrix_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[tuple[float, float, float], float, float]:
    """Eğitim verisi üzerinde ağırlık ve eşik için Grid Search (B Planı)."""
    best_f1 = -1.0
    best_weights = (0.30, 0.35, 0.35)
    best_thresh = 50.0

    # Ağırlık üçlüleri: her kural en az %10 katkı verecek şekilde (açıklanabilir hibrit yapı korunur)
    weight_grid = []
    for w1 in np.arange(0.15, 0.71, 0.05):
        for w2 in np.arange(0.15, 0.71, 0.05):
            w3 = round(1.0 - w1 - w2, 4)
            if 0.10 <= w3 <= 0.50:
                weight_grid.append((round(float(w1), 2), round(float(w2), 2), round(float(w3), 2)))

    thresholds = np.arange(15.0, 66.0, 1.0)
    for w1, w2, w3 in weight_grid:
        combined = rule_matrix_train[:, 0] * w1 + rule_matrix_train[:, 1] * w2 + rule_matrix_train[:, 2] * w3
        for th in thresholds:
            preds = (combined >= th).astype(int)
            tp = int(np.sum((preds == 1) & (y_train == 1)))
            fp = int(np.sum((preds == 1) & (y_train == 0)))
            fn = int(np.sum((preds == 0) & (y_train == 1)))
            denom = 2 * tp + fp + fn
            f1 = (2 * tp / denom) if denom > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_weights = (w1, w2, w3)
                best_thresh = float(th)

    return best_weights, best_thresh, best_f1


def print_metrics(title: str, m: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"  Karar Eşiği : {m['threshold']:.1f} / 100")
    print(f"  Accuracy    : %{m['accuracy'] * 100:.2f}")
    print(f"  Precision   : %{m['precision'] * 100:.2f}")
    print(f"  Recall      : %{m['recall'] * 100:.2f}")
    print(f"  F1-Skoru    : %{m['f1'] * 100:.2f}")
    print(f"  ROC-AUC     : {m['roc_auc']:.4f}")
    print(f"  Confusion Matrix -> TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}")


def main() -> None:
    t0 = time.perf_counter()
    df = pd.read_csv(DATA_PATH)
    df["text_"] = df["text_"].fillna("").astype(str)
    eda = pd.read_csv(EDA_CACHE)
    assert len(df) == len(eda), "EDA önbelleği veri setiyle hizalı değil."
    df["vader_compound"] = eda["vader_compound"].values
    df["y"] = (df["label"] == "CG").astype(int)

    # %70 Eğitim / %30 Test (stratified: sınıf ve kategori dengeli)
    strat_key = df["category"] + "_" + df["label"]
    train_df, test_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=strat_key
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    or_mean_words = float(train_df[train_df["label"] == "OR"]["text_"].apply(lambda t: len(tokenize(t))).mean())

    print(f"Eğitim kümesi: {len(train_df):,} yorum | Test kümesi: {len(test_df):,} yorum")
    print(f"Eğitim kümesi özgün (OR) ortalama kelime sayısı: {or_mean_words:.2f}")

    # ------------------------------------------------------------------
    # MODEL A: Başlangıç Kural Motoru (Sabit %30 / %35 / %35, Eşik=50)
    # ------------------------------------------------------------------
    baseline_engine = FakeReviewRiskEngine(
        w_density=0.30,
        w_cliche=0.35,
        w_sentiment=0.35,
        threshold=50.0,
        or_mean_words=or_mean_words,
        template_lexicon={},  # Yalnızca elle tanımlı genel kalıplar
    )
    base_test_matrix = compute_rule_matrix(
        baseline_engine,
        test_df["text_"].tolist(),
        test_df["rating"].values,
        test_df["vader_compound"].values,
    )
    base_test_scores = (
        0.30 * base_test_matrix[:, 0]
        + 0.35 * base_test_matrix[:, 1]
        + 0.35 * base_test_matrix[:, 2]
    )
    metrics_base = evaluate_predictions(test_df["y"].values, base_test_scores, threshold=50.0)
    print_metrics("MODEL A — Başlangıç Modeli (Sabit %30/%35/%35, Eşik=50, Test %30)", metrics_base)

    # Başlangıç modelinde yalnızca eşik ayarlı hâli de gözlemleyelim
    base_train_matrix = compute_rule_matrix(
        baseline_engine,
        train_df["text_"].tolist(),
        train_df["rating"].values,
        train_df["vader_compound"].values,
    )
    base_w, base_th, _ = grid_search_weights(base_train_matrix, train_df["y"].values)
    base_cal_scores = (
        base_w[0] * base_test_matrix[:, 0]
        + base_w[1] * base_test_matrix[:, 1]
        + base_w[2] * base_test_matrix[:, 2]
    )
    metrics_base_cal = evaluate_predictions(test_df["y"].values, base_cal_scores, threshold=base_th)
    print_metrics(
        f"MODEL A+ — Başlangıç + Grid Search (Ağırlık={base_w}, Eşik={base_th:.0f}, Test %30)",
        metrics_base_cal,
    )

    # ------------------------------------------------------------------
    # MODEL B: Risk Yönetimi B Planı (Eğitim Şablon Sözlüğü + Grid Search)
    # ------------------------------------------------------------------
    print("\nEğitim kümesinden şablon sözlüğü çıkarılıyor (yalnızca %70 eğitim verisi)...")
    template_lexicon = build_template_lexicon(
        train_df["text_"].tolist(),
        train_df["label"].tolist(),
        min_cg_count=15,
        min_ratio=2.2,
        max_phrases=1200,
    )
    print(f"Seçilen şablon ifade sayısı: {len(template_lexicon)}")

    bplan_engine = FakeReviewRiskEngine(
        w_density=0.30,
        w_cliche=0.35,
        w_sentiment=0.35,
        threshold=50.0,
        or_mean_words=or_mean_words,
        template_lexicon=template_lexicon,
    )
    bplan_engine.save_lexicon(OUT_DIR / "template_lexicon.json")

    bplan_train_matrix = compute_rule_matrix(
        bplan_engine,
        train_df["text_"].tolist(),
        train_df["rating"].values,
        train_df["vader_compound"].values,
    )
    bplan_test_matrix = compute_rule_matrix(
        bplan_engine,
        test_df["text_"].tolist(),
        test_df["rating"].values,
        test_df["vader_compound"].values,
    )

    best_w, best_th, train_f1 = grid_search_weights(bplan_train_matrix, train_df["y"].values)
    bplan_engine.w_density, bplan_engine.w_cliche, bplan_engine.w_sentiment = best_w
    bplan_engine.threshold = best_th

    bplan_test_scores = (
        best_w[0] * bplan_test_matrix[:, 0]
        + best_w[1] * bplan_test_matrix[:, 1]
        + best_w[2] * bplan_test_matrix[:, 2]
    )
    metrics_bplan = evaluate_predictions(test_df["y"].values, bplan_test_scores, threshold=best_th)
    print(f"Grid Search (Eğitim) en iyi ağırlıklar: Kural1={best_w[0]:.2f}, Kural2={best_w[1]:.2f}, Kural3={best_w[2]:.2f} | Eşik={best_th:.1f} | Eğitim F1=%{train_f1 * 100:.2f}")
    print_metrics(
        f"MODEL B — Kalibre Edilmiş B Planı (Ağırlık={best_w}, Eşik={best_th:.0f}, Test %30)",
        metrics_bplan,
    )

    # Her bir kuralın tek başına ayırt ediciliği (ROC-AUC)
    print("\n=== TEKİL KURAL AYIRT EDİCİLİĞİ (Test %30 ROC-AUC) ===")
    for idx_r, name in enumerate(["Kural 1 (Bilgi Yoğunluğu)", "Kural 2 (Kalıp & Şablon)", "Kural 3 (Puan-Duygu VADER)"]):
        auc_val = roc_auc_score(test_df["y"].values, bplan_test_matrix[:, idx_r])
        cg_mean = float(bplan_test_matrix[test_df["y"].values == 1, idx_r].mean())
        or_mean = float(bplan_test_matrix[test_df["y"].values == 0, idx_r].mean())
        print(f"  {name:30s} | ROC-AUC={auc_val:.4f} | CG ort={cg_mean:5.1f} | OR ort={or_mean:5.1f}")

    # Test sonuçlarını CSV olarak kaydet
    test_out = test_df[["category", "rating", "label", "vader_compound", "text_"]].copy()
    test_out["r1_density"] = np.round(bplan_test_matrix[:, 0], 2)
    test_out["r2_cliche"] = np.round(bplan_test_matrix[:, 1], 2)
    test_out["r3_sentiment"] = np.round(bplan_test_matrix[:, 2], 2)
    test_out["total_risk_score"] = np.round(bplan_test_scores, 2)
    test_out["predicted_label"] = np.where(bplan_test_scores >= best_th, "CG", "OR")
    test_out.to_csv(OUT_DIR / "test_tahminleri.csv", index=False)

    # Özet metrikleri JSON olarak kaydet
    summary_payload = {
        "split": {"train_size": len(train_df), "test_size": len(test_df), "or_mean_words": round(or_mean_words, 2)},
        "model_a_baseline": {k: v for k, v in metrics_base.items() if k != "cm"},
        "model_a_calibrated": {
            "weights": list(base_w),
            **{k: v for k, v in metrics_base_cal.items() if k != "cm"},
        },
        "model_b_bplan": {
            "weights": list(best_w),
            "lexicon_size": len(template_lexicon),
            "train_f1": round(train_f1, 4),
            **{k: v for k, v in metrics_bplan.items() if k != "cm"},
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "deney_sonuclari.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Örnek açıklanabilir çıktılar üret (2 doğru CG, 2 doğru OR, 1 düşük yıldızlı VADER uyuşmazlığı, 1 hatalı örnek)
    samples = []
    # 1. Yüksek skorlu doğru CG
    cg_correct = test_out[(test_out["label"] == "CG") & (test_out["predicted_label"] == "CG")].sort_values(
        "total_risk_score", ascending=False
    )
    # 2. Düşük yıldızlı ama yüksek VADER uyuşmazlıklı CG
    cg_vader = test_out[
        (test_out["label"] == "CG")
        & (test_out["predicted_label"] == "CG")
        & (test_out["rating"] <= 2.0)
        & (test_out["r3_sentiment"] >= 55.0)
    ].sort_values("total_risk_score", ascending=False)
    # 3. Düşük skorlu doğru OR
    or_correct = test_out[(test_out["label"] == "OR") & (test_out["predicted_label"] == "OR")].sort_values(
        "total_risk_score", ascending=True
    )
    # 4. Hata analizi: Yanlış negatif (CG ama OR sanılan) ve Yanlış pozitif (OR ama CG sanılan)
    fn_err = test_out[(test_out["label"] == "CG") & (test_out["predicted_label"] == "OR")].head(1)
    fp_err = test_out[(test_out["label"] == "OR") & (test_out["predicted_label"] == "CG")].head(1)

    picked = [
        ("ÖRNEK 1 — Yüksek Riskli Sahte Yorum (Doğru Pozitif / TP)", cg_correct.iloc[5]),
        ("ÖRNEK 2 — Düşük Yıldız + Olumlu Metin Uyuşmazlığı (TP)", cg_vader.iloc[0] if len(cg_vader) else cg_correct.iloc[10]),
        ("ÖRNEK 3 — Düşük Riskli Özgün Yorum (Doğru Negatif / TN)", or_correct.iloc[10]),
        ("ÖRNEK 4 — Hata Analizi: Kaçırılan Sahte Yorum (Yanlış Negatif / FN)", fn_err.iloc[0]),
        ("ÖRNEK 5 — Hata Analizi: Yanlış Alarm Verilen Özgün Yorum (Yanlış Pozitif / FP)", fp_err.iloc[0]),
    ]
    report_lines = []
    for header, row in picked:
        bd = bplan_engine.evaluate_review(row["text_"], row["rating"], row["vader_compound"])
        report_lines.append("=" * 78)
        report_lines.append(header)
        report_lines.append("=" * 78)
        report_lines.append(bd.format_turkish_report(row["text_"], row["rating"], row["label"]))
        report_lines.append("")

    (OUT_DIR / "ornek_aciklanabilir_ciktilar.txt").write_text("\n".join(report_lines), encoding="utf-8")

    # ---- GRAFİKLER ----
    plt.rcParams["figure.dpi"] = 150

    # Grafik 4: Karmaşıklık Matrisleri (Başlangıç vs B Planı)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, m, title in [
        (axes[0], metrics_base, "Model A: Başlangıç (%30/%35/%35, Eşik=50)"),
        (axes[1], metrics_bplan, f"Model B: Kalibre B Planı ({int(best_w[0]*100)}/{int(best_w[1]*100)}/{int(best_w[2]*100)}, Eşik={best_th:.0f})"),
    ]:
        cm = m["cm"]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Tahmin: OR (Özgün)", "Tahmin: CG (Sahte)"])
        ax.set_yticklabels(["Gerçek: OR (Özgün)", "Gerçek: CG (Sahte)"])
        ax.set_title(title, fontsize=10.5)
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                color = "white" if val > cm.max() * 0.55 else "black"
                ax.text(j, i, f"{val:,}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig4_karmasiklik_matrisi.png", bbox_inches="tight")
    plt.close()

    # Grafik 5: B Planı Risk Skoru Dağılımı (CG vs OR)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(0, 100, 35)
    ax.hist(bplan_test_scores[test_df["y"].values == 0], bins=bins, alpha=0.65, color="#2ecc71", label="OR (Özgün Gerçek)", density=True)
    ax.hist(bplan_test_scores[test_df["y"].values == 1], bins=bins, alpha=0.65, color="#e74c3c", label="CG (Bilgisayar Üretimi Sahte)", density=True)
    ax.axvline(best_th, color="#1f2937", linestyle="--", linewidth=2, label=f"Karar Eşiği ({best_th:.0f})")
    ax.set_title("Test Kümesi Risk Skoru Dağılımı (Model B — Kalibre Edilmiş Kural Motoru)")
    ax.set_xlabel("Toplam Şüphe / Risk Skoru (0–100)")
    ax.set_ylabel("Yoğunluk")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig5_risk_skoru_dagilimi.png", bbox_inches="tight")
    plt.close()

    # Grafik 6: Model Karşılaştırması (Doğruluk, Kesinlik, Duyarlılık, F1-Skoru)
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    metric_names = ["Doğruluk\n(Accuracy)", "Kesinlik\n(Precision)", "Duyarlılık\n(Recall)", "F1-Skoru"]
    vals_a = [metrics_base["accuracy"] * 100, metrics_base["precision"] * 100, metrics_base["recall"] * 100, metrics_base["f1"] * 100]
    vals_acal = [metrics_base_cal["accuracy"] * 100, metrics_base_cal["precision"] * 100, metrics_base_cal["recall"] * 100, metrics_base_cal["f1"] * 100]
    vals_b = [metrics_bplan["accuracy"] * 100, metrics_bplan["precision"] * 100, metrics_bplan["recall"] * 100, metrics_bplan["f1"] * 100]

    x = np.arange(len(metric_names))
    w = 0.25
    b1 = ax.bar(x - w, vals_a, width=w, label="Model A: Başlangıç (Sabit 30/35/35)", color="#94a3b8")
    b2 = ax.bar(x, vals_acal, width=w, label="Model A+: Başlangıç + Grid Search", color="#3b82f6")
    b3 = ax.bar(x + w, vals_b, width=w, label="Model B: B Planı (Şablon Sözlüğü + Grid Search)", color="#10b981")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"%{h:.1f}", ha="center", va="bottom", fontsize=8.5)

    ax.axhline(80, color="#ef4444", linestyle=":", linewidth=1.5, label="Hipotez Hedefi (%80 F1)")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Başarı Oranı (%)")
    ax.set_title("Ön Uygulama Model Performans Karşılaştırması (Test Kümesi: 12.130 Yorum)", pad=36)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig6_model_karsilastirma.png", bbox_inches="tight")
    plt.close()

    print(f"\nToplam çalışma süresi: {time.perf_counter() - t0:.2f} saniye")
    print(f"Tüm çıktılar kaydedildi: {OUT_DIR}")


if __name__ == "__main__":
    main()
