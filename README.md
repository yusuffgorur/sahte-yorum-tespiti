# E-Ticaret Yorumlarında Kural Tabanlı ve Açıklanabilir Sahte İçerik Tespiti

Kayseri Üniversitesi Yazılım Mühendisliği proje çalışmam kapsamında geliştirdiğim, e-ticaret ürün yorumlarındaki sahte/bilgisayar üretimi (`CG`) içerikleri **hafif, hızlı ve gerekçesini açıklayabilen** bir kural motoruyla tespit eden Python uygulaması.

Derin öğrenme modelleri yüksek donanım gerektirip bir yoruma neden "sahte" dediğini açıklayamadığı için bu projede bilerek **yapay sinir ağı yerine kural tabanlı ve şeffaf** bir yaklaşım kurdum. Sistem her yorum için **0-100 arası risk skoru** üretir ve hangi kuraldan kaç puan geldiğini satır satır açıklar.

---

## Veri Seti

Projede Kaggle üzerinde açık erişimli olarak paylaşılan **Amazon Fake Reviews Dataset** (`mexwell/fake-reviews-dataset`, Salminen vd., 2022) kullanıldı:

- **Toplam yorum:** 40.432 (eksik veri yok)
- **Sınıf dengesi:** 20.216 sahte (`CG`) / 20.216 özgün (`OR`)
- **Kategori sayısı:** 10 farklı ürün kategorisi
- **Deney ayrımı:** Veri sızıntısını önlemek için kategori ve sınıf dengeli **%70 eğitim (28.302) / %30 test (12.130)**

![Veri Dağılımı](images/fig1_veri_dagilimi.png)

---

## Nasıl Çalışıyor? (3 Kural + Normalizasyon)

`risk_engine.py` içindeki `FakeReviewRiskEngine` sınıfı her yorumu 3 bağımsız kuraldan geçirir:

1. **Kural 1 - Metin Uzunluğu ve Bilgi Yoğunluğu (%50):** Yorum kısalığı, ortalama kelime uzunluğu, sözcük çeşitliliği (`TTR = benzersiz kelime / toplam kelime`) ve yorum içi 2-gram tekrar oranını puanlar.
2. **Kural 2 - Kalıp Övgü ve Şablon İfadeler (%35):** 41 genel e-ticaret kalıp övgüsünü (`regex`) ve yalnızca `%70` eğitim verisinden istatistiksel oranla çıkarılan 1.200 sahte-baskın 2-gram/3-gram şablonunu tarar.
3. **Kural 3 - Puan-Metin Duygu Uyuşmazlığı (%15):** VADER duygu skoru (`[-1, +1]`) ile yıldız puanından beklenen duyguyu (`(rating - 3) / 2`) karşılaştırır. Özellikle 1-2 yıldızlı sahte yorumların metin olarak olumlu çıkması güçlü bir tutarsızlık sinyalidir.

Tüm kural puanları `[0, 100]` aralığına, ağırlıklar ise toplamı `1` olacak şekilde normalize edilir. Karar eşiği (`42`) üzerindeki yorumlar **Sahte / Şüpheli (CG)** olarak işaretlenir.

![Yıldız Puanı ve VADER İlişkisi](images/fig3_vader_puan_iliskisi.png)

---

## Test Sonuçları (12.130 Hiç Görülmemiş Yorum)

Önce başlangıçtaki sabit ağırlıkları (`%30 / %35 / %35`, eşik `50`) denedim. Kesinlik yüksek kalsa da duyarlılık çok düşük olduğu için (`%17,05` F1), yalnızca eğitim verisi üzerinde **Grid Search** ile ağırlık ve eşik kalibrasyonu yaptım:

| Model | Ağırlık (K1 / K2 / K3) | Eşik | Doğruluk | Kesinlik | Duyarlılık | F1-Skoru | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** (Başlangıç, 41 genel kalıp) | %30 / %35 / %35 | 50 | %54,43 | %94,82 | %9,37 | %17,05 | 0,7509 |
| **Model A+** (Grid Search) | %60 / %30 / %10 | 29 | %71,85 | %67,89 | %82,92 | %74,65 | 0,8065 |
| **Model B** (1.200 şablon + Grid Search) | **%50 / %35 / %15** | **42** | **%81,84** | **%81,29** | **%82,72** | **%82,00** | **0,8858** |

- Eğitim F1-skoru **%82,63**, test F1-skoru **%82,00** (aşırı öğrenme yok).
- Karmaşıklık matrisi (Model B): `TN = 4.910`, `FP = 1.155`, `FN = 1.048`, `TP = 5.017`.
- Tüm 40.432 yorumun analizi ve kalibrasyonu standart dizüstü bilgisayarda GPU olmadan **~21 saniyede** tamamlandı.

![Model Karşılaştırması](images/fig6_model_karsilastirma.png)
![Karmaşıklık Matrisi](images/fig4_karmasiklik_matrisi.png)
![Risk Skoru Dağılımı](images/fig5_risk_skoru_dagilimi.png)

---

## Örnek Açıklanabilir Çıktı

```text
Yorum (2 yıldız): "I liked Snowman so I read it and thought it was good. I have read all the books in this series and I am a fan of the TV show, so I read it. It was great..."
Tahmin: ŞÜPHELİ / SAHTE (CG) | Toplam Risk Skoru: 92.8 / 100 (Eşik: 42.0)
  • Kural 1 (Bilgi Yoğunluğu): 90.0/100 (Katkı: +45.0)
      - Çok düşük sözcük özgüllüğü (ort. kelime uzunluğu 3.10 karakter).
      - Çok düşük sözcük çeşitliliği (TTR=0.56; yüksek kelime tekrarı).
      - Yüksek ifade tekrarı (tekrarlanan 2-gram oranı %21.6).
  • Kural 2 (Kalıp Övgü & Şablon): 100.0/100 (Katkı: +35.0)
      - 7 bilgisayar üretimi şablon ifadesi eşleşti: 'good i have' (18.2x), 'very interested in' (14.5x)...
  • Kural 3 (Puan-Duygu Uyuşmazlığı): 85.0/100 (Katkı: +12.8)
      - Güçlü uyuşmazlık: 2 yıldız verilmesine rağmen metin belirgin biçimde olumlu (VADER=+0.95).
```

---

## Proje Yapısı

```text
sahte-yorum-tespiti/
├── download_dataset.py    # Kaggle'dan Amazon Fake Reviews veri setini indirir
├── eda.py                 # Keşifsel veri analizi, VADER hesaplama ve fig1-fig3
├── risk_engine.py         # 3 kurallı açıklanabilir risk motoru (FakeReviewRiskEngine)
├── run_experiment.py      # %70/%30 ayrım, Grid Search kalibrasyonu, test ve fig4-fig6
├── demo.py                # Örnek yorumlar üzerinde hızlı komut satırı demosu
├── requirements.txt       # Python bağımlılıkları
├── images/                # Üretilen matplotlib grafikleri (fig1-fig6)
└── outputs/               # Deney özeti, şablon sözlüğü ve örnek çıktılar
```

---

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
```

Hızlı demo çalıştırmak için (veri setini indirmeden örnek yorumları test eder):

```bash
python demo.py
```

Tüm deneyi sıfırdan çalıştırmak için:

```bash
python download_dataset.py
python eda.py
python run_experiment.py
```

---

## Geliştirici

- **Yusuf Görür** - Kayseri Üniversitesi, Yazılım Mühendisliği
- **Danışman:** Dr. Öğr. Üyesi Hatice Arslantaş Dalboy
- **Lisans:** MIT
