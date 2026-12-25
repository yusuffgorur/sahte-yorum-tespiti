"""E-Ticaret Yorumlarında Kural Tabanlı ve Açıklanabilir Sahte İçerik Risk Motoru.

Bu modül proje önerisinde tanımlanan 3 temel kuralı uygular:
  1. Metin Uzunluğu ve Bilgi Yoğunluğu Kuralı (Başlangıç ağırlığı: %30)
  2. Kalıp Övgü ve Şablon İfadeler Kuralı (Başlangıç ağırlığı: %35)
  3. Puan - Metin Duygu Uyuşmazlığı Kuralı - VADER (Başlangıç ağırlığı: %35)

Her yorum için 0-100 arası bir şüphe skoru ve kural bazlı açıklanabilir gerekçe raporu üretir.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterable

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Alan uzmanı tarafından tanımlanan genel e-ticaret kalıp övgü ifadeleri (İngilizce veri seti için)
MANUAL_CLICHE_PATTERNS: list[str] = [
    r"\bgreat product\b",
    r"\bhighly recommend\b",
    r"\bwould recommend\b",
    r"\bdefinitely recommend\b",
    r"\bwell made\b",
    r"\bgood quality\b",
    r"\bgreat quality\b",
    r"\bexcellent quality\b",
    r"\bworks great\b",
    r"\bwork great\b",
    r"\bfor the price\b",
    r"\bworth the money\b",
    r"\bgreat value\b",
    r"\blove this\b",
    r"\blove it\b",
    r"\blove the\b",
    r"\bvery comfortable\b",
    r"\bvery happy with\b",
    r"\bvery pleased\b",
    r"\beasy to use\b",
    r"\bthe only problem\b",
    r"\bonly problem is\b",
    r"\bthe only reason\b",
    r"\bthis is a great\b",
    r"\bis a great\b",
    r"\bwill buy again\b",
    r"\bbuy again\b",
    r"\bdoes the job\b",
    r"\bjust as described\b",
    r"\bas described\b",
    r"\bfast shipping\b",
    r"\bfive stars\b",
    r"\b5 stars\b",
    r"\bperfect fit\b",
    r"\bfits great\b",
    r"\bfits well\b",
    r"\blooks great\b",
    r"\bvery sturdy\b",
    r"\bvery durable\b",
    r"\bvery nice\b",
    r"\bvery good\b",
]

TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def build_template_lexicon(
    texts: Iterable[str],
    labels: Iterable[str],
    min_cg_count: int = 20,
    min_ratio: float = 2.5,
    max_phrases: int = 400,
) -> dict[str, float]:
    """Yalnızca eğitim verisinden CG'ye özgü şablon 2-gram/3-gram sözlüğü çıkarır.

    Veri sızıntısını (data leakage) önlemek için yalnızca train alt kümesinde çalıştırılır.
    Dönüş: {kalip_ifade: log_olasilik_agirligi}
    """
    cg_counts: Counter[str] = Counter()
    or_counts: Counter[str] = Counter()

    for text, label in zip(texts, labels):
        toks = tokenize(text)
        seen: set[str] = set()
        for n in (2, 3):
            for i in range(len(toks) - n + 1):
                seen.add(" ".join(toks[i : i + n]))
        if label == "CG":
            cg_counts.update(seen)
        else:
            or_counts.update(seen)

    candidates: list[tuple[float, int, str]] = []
    for phrase, c_cg in cg_counts.items():
        if c_cg < min_cg_count:
            continue
        c_or = or_counts[phrase]
        ratio = (c_cg + 1.0) / (c_or + 1.0)
        if ratio >= min_ratio:
            candidates.append((ratio, c_cg, phrase))

    # Önce oran ve frekans dengesine göre en ayırt edici kalıpları seç
    candidates.sort(key=lambda x: (x[0] * (x[1] ** 0.35)), reverse=True)
    selected = candidates[:max_phrases]
    return {phrase: round(min(ratio, 25.0), 3) for ratio, _, phrase in selected}


@dataclass
class RuleBreakdown:
    """Tek bir yorum için açıklanabilir risk analizi sonucu."""

    total_score: float
    prediction: str
    threshold: float
    rule1_score: float
    rule2_score: float
    rule3_score: float
    rule1_weighted: float
    rule2_weighted: float
    rule3_weighted: float
    rule1_reasons: list[str]
    rule2_reasons: list[str]
    rule3_reasons: list[str]

    def format_turkish_report(self, text: str, rating: float, true_label: str | None = None) -> str:
        decision = "ŞÜPHELİ / SAHTE (CG)" if self.prediction == "CG" else "ÖZGÜN / GERÇEK (OR)"
        lines = [
            f"Yorum ({rating:.0f} yıldız): \"{text[:220]}{'...' if len(text) > 220 else ''}\"",
            f"Tahmin: {decision} | Toplam Risk Skoru: {self.total_score:.1f} / 100 (Eşik: {self.threshold:.1f})",
        ]
        if true_label is not None:
            gercek = "CG (Sahte)" if true_label == "CG" else "OR (Özgün)"
            durum = "DOĞRU" if self.prediction == true_label else "HATALI"
            lines.append(f"Gerçek Etiket: {gercek} -> [{durum}]")

        lines.append(
            f"  • Kural 1 (Bilgi Yoğunluğu): {self.rule1_score:.1f}/100 (Katkı: +{self.rule1_weighted:.1f})"
        )
        for r in self.rule1_reasons:
            lines.append(f"      - {r}")

        lines.append(
            f"  • Kural 2 (Kalıp Övgü & Şablon): {self.rule2_score:.1f}/100 (Katkı: +{self.rule2_weighted:.1f})"
        )
        for r in self.rule2_reasons:
            lines.append(f"      - {r}")

        lines.append(
            f"  • Kural 3 (Puan-Duygu Uyuşmazlığı): {self.rule3_score:.1f}/100 (Katkı: +{self.rule3_weighted:.1f})"
        )
        for r in self.rule3_reasons:
            lines.append(f"      - {r}")
        return "\n".join(lines)


class FakeReviewRiskEngine:
    """Açıklanabilir 3 kurallı sahte yorum risk skorlama motoru."""

    def __init__(
        self,
        w_density: float = 0.30,
        w_cliche: float = 0.35,
        w_sentiment: float = 0.35,
        threshold: float = 50.0,
        or_mean_words: float = 75.0,
        template_lexicon: dict[str, float] | None = None,
    ) -> None:
        total_w = w_density + w_cliche + w_sentiment
        self.w_density = w_density / total_w
        self.w_cliche = w_cliche / total_w
        self.w_sentiment = w_sentiment / total_w
        self.threshold = threshold
        self.or_mean_words = or_mean_words
        self.template_lexicon = template_lexicon or {}
        self._manual_regexes = [re.compile(p, re.IGNORECASE) for p in MANUAL_CLICHE_PATTERNS]
        self._analyzer = SentimentIntensityAnalyzer()

    def score_information_density(self, text: str, tokens: list[str] | None = None) -> tuple[float, list[str]]:
        """Kural 1: Metin Uzunluğu ve Bilgi Yoğunluğu (0–100)."""
        toks = tokens if tokens is not None else tokenize(text)
        n_words = len(toks)
        if n_words == 0:
            return 100.0, ["Yorum boş veya anlamlı kelime içermiyor (+100)."]

        reasons: list[str] = []
        score = 0.0

        # 1a. Metin sığlığı (özgün ortalama kelime sayısının belirgin altında olması)
        if n_words < 15:
            score += 22.0
            reasons.append(f"Çok kısa metin ({n_words} kelime < 15; somut detay yetersiz).")
        elif n_words < 35:
            score += 14.0
            reasons.append(f"Kısa metin ({n_words} kelime; özgün ortalama ~{self.or_mean_words:.0f}).")
        elif n_words < self.or_mean_words * 0.75:
            score += 6.0
            reasons.append(f"Orta-kısa metin ({n_words} kelime).")

        # 1b. Ortalama kelime uzunluğu (sözcük özgüllüğü / bilgi taşıma gücü)
        avg_word_len = sum(len(w) for w in toks) / n_words
        if avg_word_len < 3.85:
            score += 36.0
            reasons.append(f"Çok düşük sözcük özgüllüğü (ort. kelime uzunluğu {avg_word_len:.2f} karakter).")
        elif avg_word_len < 4.15:
            score += 24.0
            reasons.append(f"Düşük sözcük özgüllüğü (ort. kelime uzunluğu {avg_word_len:.2f} karakter).")
        elif avg_word_len < 4.45:
            score += 12.0
            reasons.append(f"Sınırda sözcük özgüllüğü (ort. kelime uzunluğu {avg_word_len:.2f} karakter).")

        # 1c. Sözcük çeşitliliği (Type-Token Ratio = benzersiz / toplam kelime)
        ttr = len(set(toks)) / n_words
        if n_words >= 12:
            if ttr < 0.60:
                score += 26.0
                reasons.append(f"Çok düşük sözcük çeşitliliği (TTR={ttr:.2f}; yüksek kelime tekrarı).")
            elif ttr < 0.72:
                score += 16.0
                reasons.append(f"Düşük sözcük çeşitliliği (TTR={ttr:.2f}).")
            elif ttr < 0.79:
                score += 8.0
                reasons.append(f"Orta-düşük sözcük çeşitliliği (TTR={ttr:.2f}).")

        # 1d. Yorum içi 2-gram tekrarı (şablon cümle döngüsü)
        if n_words >= 10:
            bigrams = [f"{toks[i]} {toks[i + 1]}" for i in range(n_words - 1)]
            repeated = sum(c - 1 for c in Counter(bigrams).values() if c > 1)
            rep_rate = repeated / len(bigrams)
            if rep_rate >= 0.12:
                score += 22.0
                reasons.append(f"Yüksek ifade tekrarı (tekrarlanan 2-gram oranı %{rep_rate * 100:.1f}).")
            elif rep_rate >= 0.05:
                score += 12.0
                reasons.append(f"Belirgin ifade tekrarı (tekrarlanan 2-gram oranı %{rep_rate * 100:.1f}).")

        if not reasons:
            reasons.append(
                f"Bilgi yoğunluğu normal ({n_words} kelime, ort. {avg_word_len:.2f} harf, TTR={ttr:.2f})."
            )

        return min(score, 100.0), reasons

    def score_cliche_templates(self, text: str, tokens: list[str] | None = None) -> tuple[float, list[str]]:
        """Kural 2: Kalıp Övgü ve Şablon İfadeler Kuralı (0–100)."""
        toks = tokens if tokens is not None else tokenize(text)
        n_words = max(len(toks), 1)
        reasons: list[str] = []
        score = 0.0

        # 2a. Elle tanımlanmış genel kalıp övgü ifadeleri (Regex)
        manual_hits: list[str] = []
        for regex in self._manual_regexes:
            m = regex.search(text)
            if m:
                manual_hits.append(m.group(0).lower())

        if manual_hits:
            density = len(manual_hits) / (n_words / 25.0)
            pts = min(55.0, len(manual_hits) * 14.0 + density * 10.0)
            score += pts
            shown = ", ".join(f"'{h}'" for h in manual_hits[:5])
            reasons.append(f"{len(manual_hits)} genel kalıp övgü tespit edildi: {shown}.")

        # 2b. Veri odaklı e-ticaret şablon sözlüğü (B Planı aktifse)
        if self.template_lexicon and len(toks) >= 2:
            matched_templates: list[tuple[str, float]] = []
            seen_ngrams: set[str] = set()
            for n in (2, 3):
                for i in range(len(toks) - n + 1):
                    ng = " ".join(toks[i : i + n])
                    if ng not in seen_ngrams and ng in self.template_lexicon:
                        seen_ngrams.add(ng)
                        matched_templates.append((ng, self.template_lexicon[ng]))

            if matched_templates:
                matched_templates.sort(key=lambda x: x[1], reverse=True)
                # Her eşleşen yüksek oranlı şablon için ağırlıklı katkı
                raw_pts = sum(min(30.0, 10.0 + 2.5 * ratio) for _, ratio in matched_templates)
                pts = min(100.0, raw_pts)
                score += pts
                shown = ", ".join(f"'{p}' ({r:.1f}x)" for p, r in matched_templates[:4])
                reasons.append(
                    f"{len(matched_templates)} bilgisayar üretimi şablon ifadesi eşleşti: {shown}."
                )

        if not reasons:
            reasons.append("Kalıp övgü veya şablon ifade tespit edilmedi.")

        return min(score, 100.0), reasons

    def score_sentiment_mismatch(
        self,
        text: str,
        rating: float,
        vader_compound: float | None = None,
    ) -> tuple[float, list[str]]:
        """Kural 3: Puan – Metin Duygu Uyuşmazlığı Kuralı (VADER, 0–100)."""
        compound = (
            vader_compound
            if vader_compound is not None
            else self._analyzer.polarity_scores(text)["compound"]
        )
        # 1 yıldız -> -1.0, 3 yıldız -> 0.0, 5 yıldız -> +1.0
        expected = (float(rating) - 3.0) / 2.0
        gap = abs(compound - expected)
        reasons: list[str] = []
        score = 0.0

        # 3a. Düşük yıldız verilip olumlu metin yazılması (CG'de çok belirgin!)
        if rating <= 2.0 and compound >= 0.40:
            score += 85.0
            reasons.append(
                f"Güçlü uyuşmazlık: {rating:.0f} yıldız verilmesine rağmen metin belirgin biçimde olumlu (VADER={compound:+.2f})."
            )
        elif rating <= 2.0 and compound >= 0.10:
            score += 55.0
            reasons.append(
                f"Orta uyuşmazlık: {rating:.0f} yıldız için metin beklenenden olumlu (VADER={compound:+.2f})."
            )
        elif rating == 3.0 and compound >= 0.65:
            score += 55.0
            reasons.append(
                f"Abartılı olumluluk: 3 yıldız verilmesine rağmen metin aşırı pozitif (VADER={compound:+.2f})."
            )
        # 3b. Yüksek yıldız verilip olumsuz/nötr metin yazılması
        elif rating >= 4.0 and compound <= -0.15:
            score += 80.0
            reasons.append(
                f"Güçlü uyuşmazlık: {rating:.0f} yıldız verilmesine rağmen metin olumsuz (VADER={compound:+.2f})."
            )
        elif rating >= 4.0 and compound < 0.15:
            score += 45.0
            reasons.append(
                f"Hafif uyuşmazlık: {rating:.0f} yıldız için metin nötr/duygusuz (VADER={compound:+.2f})."
            )
        else:
            # Genel sürekli sapma katkısı
            if gap > 0.60:
                score += min(40.0, (gap - 0.40) * 45.0)
                reasons.append(
                    f"Puan-duygu sapması (beklenen={expected:+.2f}, VADER={compound:+.2f}, fark={gap:.2f})."
                )
            else:
                reasons.append(
                    f"Puan ve metin duygusu tutarlı ({rating:.0f} yıldız, VADER={compound:+.2f})."
                )

        return min(score, 100.0), reasons

    def evaluate_review(
        self,
        text: str,
        rating: float,
        vader_compound: float | None = None,
    ) -> RuleBreakdown:
        toks = tokenize(text)
        r1, reasons1 = self.score_information_density(text, toks)
        r2, reasons2 = self.score_cliche_templates(text, toks)
        r3, reasons3 = self.score_sentiment_mismatch(text, rating, vader_compound)

        w1 = self.w_density * r1
        w2 = self.w_cliche * r2
        w3 = self.w_sentiment * r3
        total = min(100.0, w1 + w2 + w3)
        pred = "CG" if total >= self.threshold else "OR"

        return RuleBreakdown(
            total_score=total,
            prediction=pred,
            threshold=self.threshold,
            rule1_score=r1,
            rule2_score=r2,
            rule3_score=r3,
            rule1_weighted=w1,
            rule2_weighted=w2,
            rule3_weighted=w3,
            rule1_reasons=reasons1,
            rule2_reasons=reasons2,
            rule3_reasons=reasons3,
        )

    def save_lexicon(self, path: Path) -> None:
        path.write_text(json.dumps(self.template_lexicon, indent=2, ensure_ascii=False), encoding="utf-8")
