# Proje Görselleri Kataloğu (Sunum, Rapor ve Proje Değerlendirmesi)

Bu klasör, **BM492 — Tıbbi İstatistik ve Tıp Bilişimine Giriş** dönem projesi (*Kardiyovasküler Hastalık Riski Tahmininde Random Forest Uygulaması ve Klinik Karar Destek Sistemi [CDSS]*) için **300 DPI** baskı ve yüksek çözünürlüklü sunum kalitesinde hazırlanmış **28 adet görseli** 4 ana kategori altında toplar.

Tüm sayısal değerler, olasılıklar ve kod blokları doğrudan projenin gerçek veri seti (`data/heart_cleveland_uci.csv`), eğitilmiş modelleri (`models/*.pkl`), biyoistatistik çıktıları (`outputs/*.csv`, `*.json`) ve kaynak kodlarından (`adim1..adim5`, `app_cdss.py`) üretilmiştir.

---

## 1. Proje Süreci ve Metodoloji (`01_proje_sureci/`)

| No | Dosya Adı | Ne Gösterir? | Rapor / Sunum Kullanım Yeri |
|---:|---|---|---|
| **01** | `01_crisp_dm_proje_yol_haritasi.png` | CRISP-DM'in 6 fazının projenin 5 Python adımına eşlenmesi, her aşamanın girdi/çıktıları ve temel proje metrikleri. | **Sunum:** Metodoloji & Süreç slaytı · **Rapor:** Bölüm 2 (Yöntem / CRISP-DM) |
| **02** | `02_veri_sizintisiz_on_isleme_akisi.png` | Stratified %80/%20 bölünmenin ön işlemeden önce uygulanması, `fit_transform()` / `transform()` ayrımı ve veri sızıntısı (data leakage) önleme kanıtı. | **Sunum:** Veri Ön İşleme & Güvenilirlik slaytı · **Rapor:** Bölüm 3 (Veri Ön İşleme) |
| **03** | `03_proje_dosya_ve_mimari_haritasi.png` | 4 katmanlı yazılım mimarisi: Veri Deposu (`data/`) → Analiz & Eğitim Motoru (`adim1..adim5`) → Model/Çıktı Deposu (`models/`, `outputs/`) → Streamlit CDSS (`app_cdss.py`). | **Sunum:** Teknik Mimari / Ekler slaytı · **Rapor:** Bölüm 5 / Ekler (Yazılım Yapısı) |

---

## 2. Projenin Çalışma Mantığı ve CDSS Mimarisi (`02_calisma_mantigi/`)

| No | Dosya Adı | Ne Gösterir? | Rapor / Sunum Kullanım Yeri |
|---:|---|---|---|
| **04** | `04_random_forest_calisma_mantigi.png` | 13 klinik özellikten Bagging (Bootstrapping), √13 rastgele özellik seçimi, 50 paralel karar ağacı olasılık ortalaması (Soft Voting) ve 3 kademeli eşik yönlendirmesine kadar algoritmanın adım adım işleyişi. | **Sunum:** "Random Forest Nasıl Çalışır?" slaytı · **Rapor:** Bölüm 4 (Algoritma & Modelleme) |
| **05** | `05_cdss_sistem_mimarisi_4_katman.png` | BM492 rehberindeki zorunlu **1. Girdi → 2. İşleme/Analiz → 3. Çıktı → 4. Kullanıcıya Sunum** CDSS bilgi sistemi mimarisi ve KVKK / tıbbi etik çerçevesi. | **Sunum:** CDSS Sistem Mimarisi slaytı · **Rapor:** Bölüm 6 (CDSS Tasarımı) |
| **06** | `06_uc_kademeli_klinik_karar_ve_esik_mantigi.png` | Bağımsız test setindeki ($n=61$) tüm sağlıklı (33) ve hasta (28) bireylerin gerçek RF olasılıklarının Tarama Eşiği ($c=0.3699$) ve Youden Eşiği ($c^*=0.4783$) üzerindeki dağılımı ve gri zonun yakaladığı sınırda hasta. | **Sunum:** "Neden Çift Klinik Eşik?" slaytı · **Rapor:** Bölüm 5 (Kesim Noktası Analizi) |
| **07** | `07_cdss_arayuz_yuksek_risk_vaka.png` | Yüksek riskli Olgu 3 (62Y Erkek: RF **%98.4**, 50/50 ağaç) için canlı Streamlit CDSS arayüzü, risk termometresi, baz model kıyaslaması ve hasta bazlı açıklanabilirlik kartı. | **Sunum:** Canlı Demo / Vaka Sunumu slaytı · **Rapor:** Bölüm 6 (CDSS Ekran Çıktısı) |
| **08** | `08_cdss_uc_vaka_karsilastirma_ekrani.png` | `app_cdss.py`'deki 3 hazır vakanın yan yana karşılaştırması: Olgu 1 (**%1.5** Düşük Risk), Olgu 2 (**%40.1** Orta/Gri Zon — tekil CART'ın %9.1 ile kaçırdığı vaka!) ve Olgu 3 (**%98.4** Yüksek Risk). | **Sunum:** Vaka Senaryoları Karşılaştırma slaytı · **Rapor:** Bölüm 6 (Vaka Değerlendirmeleri) |

---

## 3. Kodlarda Bulunan Kritik Yerler (`03_kritik_kodlar/`)

Her görsel doğrudan ilgili `.py` dosyasının gerçek satır numaraları, sözdizimi renklendirmesi, kritik satır vurgusu ve *"Neden Kritik? / Projeye Etkisi"* değerlendirme bandı ile üretilmiştir.

| No | Dosya Adı | Kaynak Dosya & Satır | Kritik Algoritmik / İstatistiksel Nokta |
|---:|---|---|---|
| **09** | `09_kod_veri_sizintisiz_on_isleme.png` | `adim2_on_isleme_ve_biyoistatistik.py` (Satır 451–472, 484–497) | Bölünmenin ön işlemeden önce yapılması; `SimpleImputer` ve `StandardScaler` için yalnız `X_train` üzerinde `fit_transform()`, `X_test` üzerinde `transform()`. |
| **10** | `10_kod_biyoistatistik_hipotez_testleri.png` | `adim2_on_isleme_ve_biyoistatistik.py` (Satır 163–186, 220–238) | Shapiro-Wilk ve Levene ön koşullarına göre otomatik t-Testi / Mann-Whitney U seçimi, Cohen's $d$, Ki-Kare, Cramér's $V$ ve Fisher Exact Odds Ratio hesabı. |
| **11** | `11_kod_entropi_gini_matematiksel_hesap.png` | `adim3_model_egitimi_ve_karsilastirma.py` (Satır 85–106, 132–161) | Shannon Entropisi $H(S)$, Gini Safsızlık İndeksi, Bilgi Kazancı (ID3), Kazanç Oranı (C4.5) ve $\Delta\text{Gini}$ (CART) kök düğüm optimizasyonunun sıfırdan kodlanması. |
| **12** | `12_kod_rf_gridsearch_hiperparametre.png` | `adim3_model_egitimi_ve_karsilastirma.py` (Satır 420–434, 480–498) | 5-Katlı Stratified `GridSearchCV` ile Random Forest (`n_estimators`, `max_depth`, `max_features='sqrt'`, `oob_score=True`) ve Lojistik Regresyon optimizasyonu. |
| **13** | `13_kod_optimal_cutoff_youden_ve_tarama.png` | `adim4_medikal_tani_testi_analizi.py` (Satır 98–117, 156–169) | Duyarlılık, Özgüllük, `LR+`, `LR-`, `DOR`, Youden optimal kesim noktası ($c^*=0.4783$) ve sıfır yanlış negatifli tarama eşiği ($c_{\text{tarama}}=0.3699$) hesabı. |
| **14** | `14_kod_cdss_tahmin_ve_karar_motoru.png` | `app_cdss.py` (Satır 303–313, 318–344) | Canlı CDSS tahmin motoru: 13 özellikli vektör kurulumu, 50 ağacın bireysel oy konsensüsü, baz model kıyaslaması ve 3 kademeli klinik risk yönlendirme mantığı. |

---

## 4. Veri Analizi, Biyoistatistik ve Model Performans Grafikleri (`04_veri_ve_performans_grafikleri/`)

| No | Dosya Adı | İçerik Özeti | Rapor / Sunum Kullanım Yeri |
|---:|---|---|---|
| **15** | `15_biyoistatistik_etki_buyuklugu_ozeti.png` | Sürekli değişkenler Cohen's $d$ + Mann-Whitney $p$ ve kategorik değişkenler Cramér's $V$ + Ki-Kare $p$ + Odds Ratio (`exang` OR=7.40, `sex` OR=3.57) tek panoda. | **Sunum:** Biyoistatistik Bulguları ana slaytı · **Rapor:** Bölüm 3.3 |
| **16** | `16_kok_dugum_entropi_gini_analizi.png` | 13 değişkenin kök düğümdeki ID3 (IG), C4.5 (Gain Ratio) ve CART ($\Delta\text{Gini}$) karşılaştırması (`thal <= 4.50` lider). | **Sunum:** Karar Ağacı Matematiği slaytı · **Rapor:** Bölüm 4.1 |
| **17** | `17_model_karsilastirma_genel_panosu.png` | 6 modelin Train / 5-Fold CV / Test doğruluğu (Budanmamış ağacın +%23 aşırı öğrenmesi vs RF genellemesi) ve Test ROC-AUC, Duyarlılık, Özgüllük, F1 karşılaştırması. | **Sunum:** Model Karşılaştırma ana slaytı · **Rapor:** Bölüm 4.3 & 5 |
| **18** | `18_hedef_sinif_dagilimi_ve_bolunme.png` | Tüm kohortta ($N=303$) ve Stratified Eğitim ($n=242$) / Test ($n=61$) kümelerinde sınıf oranlarının (%54.1 / %45.9) korunumu. | **Sunum:** Veri Seti Tanıtımı slaytı · **Rapor:** Bölüm 3.1 |
| **19** | `19_surekli_degiskenler_histogram_kde.png` | 5 sürekli klinik değişkenin Sağlıklı vs. Hasta gruplarına göre Histogram ve KDE dağılımları. | **Rapor:** Bölüm 3.2 (Keşifsel Veri Analizi) |
| **20** | `20_surekli_degiskenler_boxplot_aykiri.png` | 5 sürekli değişkenin grup bazlı kutu grafikleri (Boxplot) ve klinik olarak korunan 20 IQR patolojik uç değer. | **Rapor:** Bölüm 3.2 (Aykırı Değer Analizi) |
| **21** | `21_kategorik_degiskenler_risk_prevalansi.png` | En kritik 6 kategorik biyobelirtecin okunaklı alt gruplarına göre KAH prevalansı (%) ve Cramér's $V$ / $p$ değerleri. | **Sunum:** Klinik Risk Faktörleri slaytı · **Rapor:** Bölüm 3.3 |
| **22** | `22_korelasyon_isi_haritasi.png` | Pearson doğrusal ve Spearman non-parametrik korelasyon matrisleri ısı haritası. | **Rapor:** Bölüm 3.3 (Korelasyon Analizi) |
| **23** | `23_asiri_ogrenme_ve_ogrenme_egrisi.png` | `max_depth` derinliğine göre Tekil Ağaç vs. Random Forest aşırı öğrenme analizi ve RF Öğrenme Eğrisi (Learning Curve). | **Sunum:** Overfitting Kontrolü slaytı · **Rapor:** Bölüm 4.2 |
| **24** | `24_degisken_onemi_feature_importance.png` | Random Forest Gini (MDI %) ve Test Seti Permütasyon ($\Delta\text{AUC}$) değişken önemi sıralaması (İlk 5: `cp`, `thal`, `oldpeak`, `ca`, `thalach`). | **Sunum:** Açıklanabilirlik / Özellik Önemi slaytı · **Rapor:** Bölüm 4.4 |
| **25** | `25_ornek_karar_agaci_cart.png` | Yorumlanabilir budanmış CART karar ağacının ilk 3 düzey klinik bölünme kuralları (kök: `thal <= 4.5`). | **Sunum / Rapor:** Klinik Karar Kuralları örneği · Bölüm 4.1 |
| **26** | `26_karisiklik_matrisleri_4lu.png` | Altın Standart (Koroner Anjiyografi) karşısında 4'lü Karışıklık Matrisi: RF Standart (0.50), RF Youden (0.478), RF Klinik Tarama (0.370) ve Lojistik Regresyon. | **Sunum:** Tanı Testi Performansı slaytı · **Rapor:** Bölüm 5.1 |
| **27** | `27_roc_ve_pr_egrileri_auc.png` | Tüm modellerin ROC Eğrileri (**RF AUC = 0.9621**) + işaretli Youden/Tarama eşikleri ve Precision-Recall Eğrileri (**PR-AUC = 0.9430**). | **Sunum:** ROC-AUC Başarı Slaytı · **Rapor:** Bölüm 5.2 |
| **28** | `28_optimal_cutoff_ve_hata_maliyeti.png` | Kesim noktasına ($c$) göre Duyarlılık, Özgüllük, P(PB), P(NB), Youden $J$ değişimi ve Yanlış Negatif (YN) vs. Yanlış Pozitif (YP) hasta sayıları. | **Sunum:** Klinik Hata Maliyeti slaytı · **Rapor:** Bölüm 5.3 |

---

## Sunum İçin Hızlı 10 Slaytlık Önerilen Akış

Proje değerlendirme sunumunda zaman sınırlıysa en yüksek etkiyi veren 10 görsel sırası:
1. **Süreç & Metodoloji:** `01_crisp_dm_proje_yol_haritasi.png`
2. **Veri Dengesi & Biyoistatistik:** `15_biyoistatistik_etki_buyuklugu_ozeti.png` + `21_kategorik_degiskenler_risk_prevalansi.png`
3. **Veri Sızıntısız Ön İşleme (Süreç + Kod):** `02_veri_sizintisiz_on_isleme_akisi.png` + `09_kod_veri_sizintisiz_on_isleme.png`
4. **Algoritma Çalışma Mantığı:** `04_random_forest_calisma_mantigi.png` (+ `11_kod_entropi_gini_matematiksel_hesap.png`)
5. **Model Kıyas & Overfitting Kontrolü:** `17_model_karsilastirma_genel_panosu.png` + `23_asiri_ogrenme_ve_ogrenme_egrisi.png`
6. **ROC-AUC & Karışıklık Matrisleri:** `27_roc_ve_pr_egrileri_auc.png` + `26_karisiklik_matrisleri_4lu.png`
7. **Çift Klinik Eşik & Hata Maliyeti:** `06_uc_kademeli_klinik_karar_ve_esik_mantigi.png` + `13_kod_optimal_cutoff_youden_ve_tarama.png`
8. **Değişken Önemi (Klinik Açıklanabilirlik):** `24_degisken_onemi_feature_importance.png`
9. **CDSS 4 Katmanlı Mimari:** `05_cdss_sistem_mimarisi_4_katman.png` + `14_kod_cdss_tahmin_ve_karar_motoru.png`
10. **Canlı Vaka Çıktıları:** `08_cdss_uc_vaka_karsilastirma_ekrani.png` + `07_cdss_arayuz_yuksek_risk_vaka.png`
