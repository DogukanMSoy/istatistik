# 🫀 Kardiyovasküler (Kalp) Hastalık Riski Tahmininde Random Forest Uygulaması ve Klinik Karar Destek Sistemi (CDSS)

**Ders:** BM492 — Tıbbi İstatistik ve Tıp Bilişimine Giriş (2026-2027 Güz Dönemi)  
**Sorumlu Öğretim Üyesi:** Dr. Öğr. Üyesi Tuba KARAGÜL YILDIZ  
**Metodoloji:** CRISP-DM (Cross-Industry Standard Process for Data Mining)

---

## 📌 Proje Özeti ve Amaç
Bu proje, hastaların invaziv olmayan rutin demografik, klinik, laboratuvar ve efor testi bulgularını ($13$ klinik değişken) kullanarak koroner arter hastalığı ($>\%50$ lümen daralması) riskini **Random Forest (Rastgele Orman)** topluluk öğrenmesi algoritması ile tahmin eden ve hekimlere **Girdi → İşleme/Analiz → Çıktı → Kullanıcıya Sunum** mimarisinde sunan web tabanlı bir **Klinik Karar Destek Sistemi (CDSS)** prototipidir.

- **Veri Seti:** UCI Heart Disease — Cleveland Clinic Foundation ($N = 303$ gerçek, anonimleştirilmiş, açık erişimli hasta kaydı; $164$ Sağlıklı [%54.13], $139$ Kalp Hastalığı [%45.87]).
- **Ana Model Performansı (Bağımsız Test Seti, $n=61$):**
  - **ROC-AUC:** **$0.9621$** (%95 Bootstrap GA: $0.9053\text{–}0.9968$), **PR-AUC:** **$0.9430$**
  - **Standart Kesim Noktası ($c = 0.5000$):** Doğruluk $= \%90.16$, Duyarlılık $= \%89.29$, Özgüllük $= \%90.91$, F1-Skoru $= \%89.29$
  - **Youden Optimal Kesim Noktası ($c^* = 0.4783$):** Doğruluk $= \%93.44$, Duyarlılık $= \%96.43$, Özgüllük $= \%90.91$, $P(PB) = \%90.00$, $P(NB) = \%96.77$, F1-Skoru $= \%93.10$, $\text{DOR} = 270.0$
  - **Klinik Tarama / Rule-Out Kesim Noktası ($c_{\text{tarama}} = 0.3699$):** Duyarlılık $= \%100.00$, Negatif Belirleyicilik $P(NB) = \%100.00$, **Yanlış Negatif ($\text{YN}$) $= 0$**

---

## 📂 Proje Dizin Yapısı

```text
istatistik/
├── app_cdss.py                                  # Adım 5: Streamlit Web Tabanlı Klinik Karar Destek Sistemi (CDSS)
├── adim1_tanimlayici_istatistik.py              # Adım 1: Veri indirme ve tanımlayıcı istatistikler (CRISP-DM 1-2)
├── adim2_on_isleme_ve_biyoistatistik.py         # Adım 2: Hipotez testleri (t, MW-U, Ki-kare), görseller ve ön işleme (CRISP-DM 3-4)
├── adim3_model_egitimi_ve_karsilastirma.py      # Adım 3: Entropi/Gini analizi, GridSearchCV, Random Forest vs Baz Modeller (CRISP-DM 5)
├── adim4_medikal_tani_testi_analizi.py          # Adım 4: Medikal tanı testi metrikleri, ROC-AUC ve Youden Cut-off analizi (CRISP-DM 6)
├── adim5_cdss_diyagram_ve_gorseller.py          # Adım 5: CDSS mimari akış diyagramı ve ekran görüntüsü üretici (CRISP-DM 7)
├── requirements.txt                             # Gerekli Python kütüphaneleri
├── README.md                                    # Proje kurulum ve kullanım kılavuzu
├── güncelProje.pdf                              # BM492 dönem projesi ödev rehberi
├── data/
│   ├── processed.cleveland.data                 # UCI orijinal ham veri dosyası
│   ├── heart_cleveland_uci.csv                  # İşlenmiş 303 kayıtlık CSV veri seti
│   └── processed/                               # Veri sızıntısız (leakage-free) %80 Eğitim / %20 Test matrisleri
├── models/
│   ├── random_forest_best.pkl                   # Optimize edilmiş ana Random Forest modeli
│   ├── logistic_regression_best.pkl             # Baz Model 1: L2 Lojistik Regresyon (OHE+ZScore)
│   ├── logistic_regression_13feat.pkl           # CDSS kıyaslaması için 13 özellikli Lojistik Regresyon
│   ├── decision_tree_gini_best.pkl              # Baz Model 2: Budanmış CART Karar Ağacı (Gini)
│   └── decision_tree_entropy_best.pkl           # Baz Model 3: Budanmış ID3/C4.5 Karar Ağacı (Entropi)
└── outputs/
    ├── adim1..adim4_*.csv / *.json              # Tüm biyoistatistiksel analiz ve model performans tabloları
    └── figures/                                 # Analiz ve CDSS arayüzü için 300 DPI çözünürlüklü 14 grafik (fig1..fig14.png)
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Bağımlılıkların Kurulması
```bash
pip install -r requirements.txt
```

### 2. Analiz ve Modelleme Adımlarının Sırasıyla Çalıştırılması
```bash
python adim1_tanimlayici_istatistik.py
python adim2_on_isleme_ve_biyoistatistik.py
python adim3_model_egitimi_ve_karsilastirma.py
python adim4_medikal_tani_testi_analizi.py
python adim5_cdss_diyagram_ve_gorseller.py
```

### 3. Klinik Karar Destek Sistemi (CDSS) Web Uygulamasının Başlatılması
```bash
streamlit run app_cdss.py
```

---

## ⚠️ Tıbbi ve Hukuki Sorumluluk Uyarısı
Bu yazılım kesin tıbbi tanı koymaz; yalnızca hekimlerin klinik karar süreçlerini desteklemek amacıyla BM492 dersi kapsamında geliştirilmiş akademik bir **Klinik Karar Destek Sistemi (CDSS)** prototipidir. Nihai tanı ve tedavi kararı sorumlu hekime aittir.
