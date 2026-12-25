"""Tek bir yorumu risk motoruyla test etmek için basit komut satırı demosu."""
from __future__ import annotations

import json
from pathlib import Path
from risk_engine import FakeReviewRiskEngine

ROOT = Path(__file__).resolve().parent
LEXICON_PATH = ROOT / "outputs" / "template_lexicon.json"


def load_engine() -> FakeReviewRiskEngine:
    lexicon = {}
    if LEXICON_PATH.exists():
        lexicon = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    return FakeReviewRiskEngine(
        w_density=0.50,
        w_cliche=0.35,
        w_sentiment=0.15,
        threshold=42.0,
        or_mean_words=74.05,
        template_lexicon=lexicon,
    )


def main() -> None:
    engine = load_engine()

    ornekler = [
        (
            2.0,
            "I liked Snowman so I read it and thought it was good. I have read all the books in this series and I am a fan of the TV show, so I read it. It was great. I am a fan of the book club and I am very interested in seeing more.",
        ),
        (
            5.0,
            "Just received one day ago. Setup went well. App & web portal are great. Needed a few questions answered by tech support and that went smooth. Customer service prior to purchase was very informative and shipping arrived on schedule.",
        ),
    ]

    print("=== ÖRNEK YORUM ANALİZLERİ ===\n")
    for idx, (rating, text) in enumerate(ornekler, start=1):
        sonuc = engine.evaluate_review(text=text, rating=rating)
        print(f"--- Örnek {idx} ---")
        print(sonuc.format_turkish_report(text=text, rating=rating))
        print()


if __name__ == "__main__":
    main()
