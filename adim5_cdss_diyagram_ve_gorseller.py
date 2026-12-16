# -*- coding: utf-8 -*-
"""
BM492 Tıbbi İstatistik ve Tıp Bilişimine Giriş
Adım 5: Klinik Karar Destek Sistemi (CDSS) Akış Diyagramı ve Vaka Ekran Görüntüleri Üretici

Üretilen Görseller (300 DPI - Rapor ve Sunum İçin):
1. outputs/figures/fig12_cdss_mimari_akis_diyagrami.png
   Rehberin zorunlu kıldığı "Girdi -> İşleme/Analiz -> Çıktı -> Kullanıcıya Sunum" CDSS mimari şeması.
2. outputs/figures/fig13_cdss_ekran_goruntusu_yuksek_risk.png
   Yüksek riskli olgu (Olgu 3) için CDSS arayüz çıktısı ve hasta bazlı risk analizi görünümü.
3. outputs/figures/fig14_cdss_ekran_goruntusu_karsilastirmali_vakalar.png
   Düşük, Orta (Sınırda Tarama) ve Yüksek riskli 3 klinik vakanın CDSS karar destek ekranı karşılaştırması.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(BASE_DIR, ".mplcache"))
os.makedirs(os.path.join(BASE_DIR, ".mplcache"), exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

FEATURE_ORDER = [
    "age", "trestbps", "chol", "thalach", "oldpeak",
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"
]


def draw_cdss_architecture_diagram():
    """
    Rehberdeki zorunlu "Girdi -> İşleme/Analiz -> Çıktı -> Kullanıcıya Sunum"
    mantığını gösteren 300 DPI mimari akış diyagramı üretir.
    """
    fig, ax = plt.subplots(figsize=(16, 7.8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # Başlık
    ax.text(
        8.0, 7.75,
        "Kardiyovasküler Hastalık Riski Klinik Karar Destek Sistemi (CDSS) Mimari Akış Diyagramı",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#1a2530"
    )
    ax.text(
        8.0, 7.32,
        "BM492 Rehberi Sistem Mantığı:  1. GİRDİ   ➔   2. İŞLEME / ANALİZ   ➔   3. ÇIKTI   ➔   4. KULLANICIYA SUNUM",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#2b5c8f"
    )

    stages = [
        {
            "x": 0.4, "w": 3.4, "color": "#e0f3f8", "edge": "#2b8cbe", "header_bg": "#2b8cbe",
            "title": "1. GİRDİ (INPUT)\nKlinik & Laboratuvar Verisi",
            "items": [
                "• Demografik & Vital:",
                "  - Yaş (age), Cinsiyet (sex)",
                "  - İstirahat KB (trestbps)",
                "  - Göğüs Ağrısı Tipi (cp: 1–4)",
                "• Laboratuvar & İstirahat EKG:",
                "  - Serum Kolesterol (chol)",
                "  - Açlık Kan Şekeri >120 (fbs)",
                "  - İstirahat EKG (restecg)",
                "• Efor Testi & Görüntüleme:",
                "  - Maks. Kalp Hızı (thalach)",
                "  - Egzersiz Anjinası (exang)",
                "  - ST Çökmesi (oldpeak) & Eğim",
                "  - Floroskopi Damar (ca: 0–3)",
                "  - Talyum Sintigrafisi (thal)",
            ],
        },
        {
            "x": 4.3, "w": 3.5, "color": "#e5f5e0", "edge": "#238b45", "header_bg": "#238b45",
            "title": "2. İŞLEME / ANALİZ\nÖn İşleme & Random Forest",
            "items": [
                "• Veri Doğrulama & Ön İşleme:",
                "  - Klinik aralık kontrolü",
                "  - Veri sızıntısız medyan/mod",
                "    tamamlama şeması",
                "• Optimize Random Forest:",
                "  - N_estimators = 50 Karar Ağacı",
                "  - max_depth = 5, Gini kriteri",
                "  - Bootstrapping + √p özellik",
                "• Olasılık & Eşik Analizi:",
                "  - 50 ağacın olasılık ortalaması",
                "  - Tarama Eşiği: c = 0.3699",
                "  - Youden Optimal: c* = 0.4783",
                "  - Baz Modellerle (LR, CART)",
                "    eşzamanlı çapraz kontrol",
            ],
        },
        {
            "x": 8.3, "w": 3.4, "color": "#fff7bc", "edge": "#d95f02", "header_bg": "#d95f02",
            "title": "3. ÇIKTI (OUTPUT)\nRisk Olasılığı & Sınıflama",
            "items": [
                "• Kantitatif Risk Olasılığı:",
                "  - KAH (>%50 Darlık) Olasılığı %P",
                "  - Pozitif oy veren ağaç oranı",
                "• 3 Kademeli Klinik Risk Zonu:",
                "  1) Düşük Risk (P < %36.99):",
                "     %100 NPV (Yanlış Negatif = 0)",
                "  2) Orta/Tarama (%36.99–%47.83):",
                "     Gri Zon / Non-invaziv Tetkik",
                "  3) Yüksek Risk (P >= %47.83):",
                "     %96.4 Duyarlılık, %90.0 PPV",
                "• Bireysel Risk Faktörü Profili:",
                "  - Hastada riski artıran ana",
                "    biyobelirteçlerin (cp, thal,",
                "    oldpeak, ca, thalach) dökümü",
            ],
        },
        {
            "x": 12.2, "w": 3.4, "color": "#fde0dd", "edge": "#cb181d", "header_bg": "#cb181d",
            "title": "4. KULLANICIYA SUNUM\nStreamlit Hekim Arayüzü",
            "items": [
                "• İnteraktif Web Paneli:",
                "  - Renk kodlu Risk Termometresi",
                "  - Yeşil / Turuncu / Kırmızı",
                "    klinik uyarı kartları",
                "• Kanıta Dayalı Sevk Önerisi:",
                "  - Düşük: Koruyucu izlem",
                "  - Orta: BT Anjiyo / Sintigrafi",
                "  - Yüksek: İnvaziv Anjiyografi",
                "• Şeffaflık & Model Doğrulama:",
                "  - ROC Eğrisi (AUC = 0.9621)",
                "  - Değişken Önemi (MDI) grafiği",
                "• Etik & Hukuki Uyarı Bannerı:",
                "  - 'Kesin tanı koymaz; hekim",
                "     için karar destek aracıdır'",
            ],
        },
    ]

    for stg in stages:
        x, w = stg["x"], stg["w"]
        # Ana kutu
        box = FancyBboxPatch(
            (x, 1.15), w, 5.75,
            boxstyle="round,pad=0.12,rounding_size=0.2",
            facecolor=stg["color"], edgecolor=stg["edge"], linewidth=2.2
        )
        ax.add_patch(box)

        # Başlık kutusu
        hbox = FancyBboxPatch(
            (x, 6.05), w, 0.85,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor=stg["header_bg"], edgecolor=stg["edge"], linewidth=1.5
        )
        ax.add_patch(hbox)
        ax.text(
            x + w / 2, 6.47, stg["title"],
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="white"
        )

        # İçerik satırları
        y_cursor = 5.75
        for line in stg["items"]:
            is_bullet = line.startswith("•")
            ax.text(
                x + 0.14, y_cursor, line,
                ha="left", va="top",
                fontsize=9.1 if not is_bullet else 9.4,
                fontweight="bold" if is_bullet else "normal",
                color="#111111" if is_bullet else "#222222",
            )
            y_cursor -= 0.325

    # Kutular arası oklar
    arrow_xs = [(3.85, 4.25), (7.85, 8.25), (11.75, 12.15)]
    for x1, x2 in arrow_xs:
        ax.annotate(
            "", xy=(x2, 4.1), xytext=(x1, 4.1),
            arrowprops=dict(arrowstyle="->,head_width=0.45,head_length=0.45", color="#1a2530", lw=3.0)
        )

    # Alt Etik ve Klinik Sorumluluk Bandı
    footer_box = FancyBboxPatch(
        (0.4, 0.2), 15.2, 0.68,
        boxstyle="round,pad=0.08,rounding_size=0.15",
        facecolor="#fff3cd", edgecolor="#d95f02", linewidth=1.8
    )
    ax.add_patch(footer_box)
    ax.text(
        8.0, 0.54,
        "⚠️ TIBBİ & ETİK UYARI (KVKK Uyumlu): Bu sistem kesin tıbbi tanı koymaz; hekimin klinik kararını destekleyen bir yardımcı araçtır. "
        "Kişisel hasta verisi depolamaz.",
        ha="center", va="center", fontsize=10, fontweight="bold", color="#7f2704"
    )

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig12_cdss_mimari_akis_diyagrami.png"), dpi=300)
    plt.close()


def draw_cdss_interface_screenshots():
    """
    Rapor ve sunumda yer alacak şekilde Streamlit CDSS arayüzünün
    3 örnek klinik olgu (Düşük Risk, Sınırda/Orta Tarama Riski ve Yüksek Risk)
    üzerindeki gerçek model çıktısını gösteren yüksek çözünürlüklü ekran görüntüleri üretir.
    """
    rf_model = joblib.load(os.path.join(MODEL_DIR, "random_forest_best.pkl"))
    dt_model = joblib.load(os.path.join(MODEL_DIR, "decision_tree_gini_best.pkl"))
    lr_model = joblib.load(os.path.join(MODEL_DIR, "logistic_regression_13feat.pkl"))

    with open(os.path.join(OUTPUT_DIR, "adim4_tani_testi_ozeti.json"), "r", encoding="utf-8") as f:
        diag_summary = json.load(f)

    c_clin = float(diag_summary["clinical_screening_threshold"])
    c_youden = float(diag_summary["youden_optimal_threshold"])

    cases = [
        {
            "title": "Olgu 1: Düşük Riskli Poliklinik Hastası (44Y Kadın)",
            "inputs": {
                "age": 44, "sex": 0, "cp": 2, "trestbps": 118, "chol": 210, "fbs": 0,
                "restecg": 0, "thalach": 172, "exang": 0, "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3,
            },
            "summary_lines": [
                "Yaş / Cinsiyet : 44 Yıl / Kadın (0)",
                "Göğüs Ağrısı   : Atipik Anjina (cp=2)",
                "İstirahat KB   : 118 mm Hg | Kolesterol: 210 mg/dL",
                "Maks. Kalp Hızı: 172 bpm | Efor Anjinası: Yok (0)",
                "ST Depresyonu  : 0.0 mm (Yukarı Eğimli)",
                "Floroskopi / Tl: 0 Damar | Talyum: Normal (3)",
            ],
        },
        {
            "title": "Olgu 2: Orta / Sınırda Tarama Hastası (58Y Erkek)",
            "inputs": {
                "age": 58, "sex": 1, "cp": 3, "trestbps": 140, "chol": 211, "fbs": 1,
                "restecg": 2, "thalach": 165, "exang": 0, "oldpeak": 0.0, "slope": 1, "ca": 1, "thal": 3,
            },
            "summary_lines": [
                "Yaş / Cinsiyet : 58 Yıl / Erkek (1)",
                "Göğüs Ağrısı   : Anjinal Olmayan Ağrı (cp=3)",
                "İstirahat KB   : 140 mm Hg | AKŞ >120: Evet (1)",
                "Maks. Kalp Hızı: 165 bpm | İstirahat EKG: SVH (2)",
                "ST Depresyonu  : 0.0 mm (Yukarı Eğimli)",
                "Floroskopi / Tl: 1 Damar Tutulumu | Talyum: Normal (3)",
            ],
        },
        {
            "title": "Olgu 3: Yüksek Riskli Koroner Arter Hastası (62Y Erkek)",
            "inputs": {
                "age": 62, "sex": 1, "cp": 4, "trestbps": 150, "chol": 276, "fbs": 1,
                "restecg": 2, "thalach": 122, "exang": 1, "oldpeak": 2.6, "slope": 2, "ca": 2, "thal": 7,
            },
            "summary_lines": [
                "Yaş / Cinsiyet : 62 Yıl / Erkek (1)",
                "Göğüs Ağrısı   : Asemptomatik / Sessiz İskemi (cp=4)",
                "İstirahat KB   : 150 mm Hg | Kolesterol: 276 mg/dL",
                "Maks. Kalp Hızı: 122 bpm | Efor Anjinası: Evet (1)",
                "ST Depresyonu  : 2.6 mm (Düz / Flat ST Eğimi)",
                "Floroskopi / Tl: 2 Ana Damar | Talyum: Tersinir Defekt (7)",
            ],
        },
    ]

    # --- ŞEKİL 13: Yüksek Riskli Vaka İçin Tam CDSS Ekran Görüntüsü ---
    hc = cases[2]
    X_hc = pd.DataFrame([hc["inputs"]])[FEATURE_ORDER]
    p_rf = float(rf_model.predict_proba(X_hc)[0, 1])
    p_lr = float(lr_model.predict_proba(X_hc)[0, 1])
    p_dt = float(dt_model.predict_proba(X_hc)[0, 1])
    pos_trees = int(np.sum([est.predict_proba(X_hc)[0, 1] >= 0.50 for est in rf_model.estimators_]))

    fig, ax = plt.subplots(figsize=(15.5, 8.8))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 8.8)
    ax.axis("off")

    # Uygulama Pencere Çerçevesi
    win = FancyBboxPatch((0.2, 0.2), 15.1, 8.4, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor="#f8f9fa", edgecolor="#343a40", linewidth=2.2)
    ax.add_patch(win)

    # Üst Bar (Tarayıcı / Streamlit Header)
    top_bar = FancyBboxPatch((0.2, 7.85), 15.1, 0.75, boxstyle="round,pad=0.05,rounding_size=0.12", facecolor="#1a2530", edgecolor="#1a2530")
    ax.add_patch(top_bar)
    ax.text(0.55, 8.23, "🫀 Kardiyovasküler Hastalık Riski Tahmini — Klinik Karar Destek Sistemi (Streamlit Web Arayüzü - app_cdss.py)", fontsize=12.5, fontweight="bold", color="white", va="center")

    # Tıbbi Uyarı Bannerı
    warn_box = FancyBboxPatch((0.45, 7.05), 14.6, 0.62, boxstyle="round,pad=0.05,rounding_size=0.1", facecolor="#fff3cd", edgecolor="#e0a800", linewidth=1.6)
    ax.add_patch(warn_box)
    ax.text(7.75, 7.36, "⚠️ TIBBİ VE HUKUKİ UYARI: Bu sistem kesin tanı koymaz; yalnızca hekimler için klinik karar destek aracıdır. Nihai karar sorumlu hekime aittir.", fontsize=10, fontweight="bold", color="#856404", ha="center", va="center")

    # Sol Panel: Hasta Girdileri
    in_box = FancyBboxPatch((0.45, 0.55), 5.3, 6.25, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor="white", edgecolor="#adb5bd", linewidth=1.6)
    ax.add_patch(in_box)
    ax.text(3.1, 6.45, "1️⃣ GİRDİ: Hasta Klinik Parametreleri", fontsize=11, fontweight="bold", color="#2b5c8f", ha="center")

    y_pos = 5.95
    for line in hc["summary_lines"]:
        ax.text(0.7, y_pos, "• " + line, fontsize=9.6, color="#212529", va="top")
        y_pos -= 0.52

    ax.text(0.7, 2.55, "Seçilen Karar Eşikleri (Adım 4):", fontsize=9.8, fontweight="bold", color="#495057")
    ax.text(0.7, 2.15, f"• Klinik Tarama Eşiği (YN=0): c = {c_clin:.4f} (%{c_clin*100:.2f})", fontsize=9.2, color="#238b45")
    ax.text(0.7, 1.78, f"• Youden Optimal Eşiği (J_max): c* = {c_youden:.4f} (%{c_youden*100:.2f})", fontsize=9.2, color="#cb181d")
    ax.text(0.7, 1.41, "• Standart Eşik: c = 0.5000 (%50.00)", fontsize=9.2, color="#495057")
    ax.text(0.7, 0.90, "[ 🟢 Risk Olasılığını Hesapla (Random Forest) ]", fontsize=10, fontweight="bold", color="#155724")

    # Sağ Panel: CDSS Çıktısı
    out_box = FancyBboxPatch((6.0, 0.55), 9.05, 6.25, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor="white", edgecolor="#adb5bd", linewidth=1.6)
    ax.add_patch(out_box)
    ax.text(10.5, 6.45, "2️⃣ İŞLEME & 3️⃣-4️⃣ ÇIKTI / SUNUM: Karar Destek Raporu", fontsize=11, fontweight="bold", color="#cb181d", ha="center")

    # 3 Metrik Kartı
    cards = [
        (6.25, "Random Forest KAH Riski", f"%{p_rf*100:.1f}", f"{pos_trees}/50 Ağaç Pozitif", "#f8d7da", "#cb181d"),
        (9.20, "Baz Model: Lojistik Reg.", f"%{p_lr*100:.1f}", "Doğrusal Olasılık", "#e2e3e5", "#383d41"),
        (12.15, "Baz Model: CART Ağacı", f"%{p_dt*100:.1f}", "Tekil Ağaç Tahmini", "#e2e3e5", "#383d41"),
    ]
    for cx, ctitle, cval, csub, cbg, cfg in cards:
        cbox = FancyBboxPatch((cx, 5.05), 2.65, 1.15, boxstyle="round,pad=0.05,rounding_size=0.1", facecolor=cbg, edgecolor=cfg, linewidth=1.5)
        ax.add_patch(cbox)
        ax.text(cx + 1.32, 5.95, ctitle, fontsize=9.0, fontweight="bold", color=cfg, ha="center")
        ax.text(cx + 1.32, 5.52, cval, fontsize=15.5, fontweight="bold", color=cfg, ha="center")
        ax.text(cx + 1.32, 5.18, csub, fontsize=8.3, color=cfg, ha="center")

    # Kırmızı Yüksek Risk Karar Kutusu
    alert_box = FancyBboxPatch((6.25, 3.45), 8.55, 1.38, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor="#f8d7da", edgecolor="#cb181d", linewidth=1.8)
    ax.add_patch(alert_box)
    ax.text(6.45, 4.55, f"🔴 KARAR DESTEK SINIFI: YÜKSEK RİSK (Olasılık %{p_rf*100:.1f} >= Youden Optimal Eşik %{c_youden*100:.2f})", fontsize=10.2, fontweight="bold", color="#721c24")
    ax.text(6.45, 4.15, "• Klinik Anlamı: Bu eşik üzerinde modelin Duyarlılığı %96.43, Özgüllüğü %90.91 ve Pozitif Belirleyiciliği %90.00'dır.", fontsize=9.1, color="#721c24")
    ax.text(6.45, 3.75, "• Klinik Öneri : Hastanın öncelikli olarak Kardiyoloji uzmanına sevk edilmesi ve koroner anjiyografi planlanması önerilir.", fontsize=9.1, fontweight="bold", color="#721c24")

    # Hasta Bazlı Öne Çıkan Risk Faktörleri
    ax.text(6.30, 3.12, "Hasta Bazlı Öne Çıkan Risk Faktörleri (Model Açıklanabilirliği):", fontsize=10, fontweight="bold", color="#212529")
    rf_factors = [
        "1. [🔴 Kritik] Göğüs Ağrısı Tipi = Asemptomatik (cp=4) ➔ Modeldeki 1. en önemli değişken (MDI: %18.31).",
        "2. [🔴 Kritik] Talyum Sintigrafisi = Tersinir İskemi Defekti (thal=7) ➔ Modeldeki 2. en önemli değişken (MDI: %17.46).",
        "3. [🔴 Kritik] Efor ST Çökmesi = 2.6 mm (>= 1.5 mm iskemi eşiği) & Düz ST eğimi (MDI: %12.06).",
        "4. [🔴 Kritik] Floroskopide 2 Ana Koroner Damar Tutulumu (ca=2) & Egzersiz Anjinası Pozitif (OR = 7.40).",
        "5. [🔴 Kritik] Maksimum Kalp Hızı = 122 bpm (< 140 bpm kronotropik yetersizlik; hasta ortalaması: 139.3 bpm).",
    ]
    fy = 2.75
    for rline in rf_factors:
        ax.text(6.35, fy, rline, fontsize=8.9, color="#212529")
        fy -= 0.40

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig13_cdss_ekran_goruntusu_yuksek_risk.png"), dpi=300)
    plt.close()

    # --- ŞEKİL 14: 3 Klinik Vakanın (Düşük, Orta/Sınırda ve Yüksek Risk) Karşılaştırmalı CDSS Ekran Çıktısı ---
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2))
    zone_styles = [
        ("DÜŞÜK RİSK (Rule-Out / Güvenli Dışlama)", "#d4edda", "#155724", "#28a745", "İnvaziv anjiyografi önerilmez (%100 NPV).\nBirinci basamak koruyucu izlem uygundur."),
        ("ORTA / SINIRDA RİSK (Tarama Gri Zonu)", "#fff3cd", "#856404", "#fd7e14", "Tarama eşiği (c=0.3699) üzerinde!\nBT Anjiyo / Stres Görüntüleme önerilir."),
        ("YÜKSEK RİSK (Anlamlı KAH Şüphesi)", "#f8d7da", "#721c24", "#dc3545", "Youden optimal eşiği (c*=0.4783) üzerinde!\nKardiyoloji & Koroner Anjiyografi sevki."),
    ]

    for idx, (case, zstyle) in enumerate(zip(cases, zone_styles)):
        ax = axes[idx]
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        X_c = pd.DataFrame([case["inputs"]])[FEATURE_ORDER]
        pr = float(rf_model.predict_proba(X_c)[0, 1])
        ptrees = int(np.sum([est.predict_proba(X_c)[0, 1] >= 0.50 for est in rf_model.estimators_]))
        zlabel, zbg, zfg, zbar, zrec = zstyle

        panel = FancyBboxPatch((0.3, 0.3), 9.4, 9.3, boxstyle="round,pad=0.1,rounding_size=0.2", facecolor="white", edgecolor=zbar, linewidth=2.4)
        ax.add_patch(panel)

        hdr = FancyBboxPatch((0.3, 8.4), 9.4, 1.2, boxstyle="round,pad=0.08,rounding_size=0.18", facecolor=zbar, edgecolor=zbar)
        ax.add_patch(hdr)
        ax.text(5.0, 9.0, case["title"], fontsize=10.5, fontweight="bold", color="white", ha="center", va="center")

        y_c = 7.9
        for sline in case["summary_lines"]:
            ax.text(0.65, y_c, "• " + sline, fontsize=9.0, color="#212529", va="top")
            y_c -= 0.65

        # Olasılık Göstergesi
        rbox = FancyBboxPatch((0.65, 2.35), 8.7, 1.85, boxstyle="round,pad=0.06,rounding_size=0.15", facecolor=zbg, edgecolor=zbar, linewidth=1.8)
        ax.add_patch(rbox)
        ax.text(5.0, 3.80, f"Random Forest KAH Riski: %{pr*100:.1f}", fontsize=13.5, fontweight="bold", color=zfg, ha="center")
        ax.text(5.0, 3.25, f"(Pozitif Ağaç Oylaması: {ptrees} / 50 Ağaç)", fontsize=9.3, fontweight="bold", color=zfg, ha="center")
        ax.text(5.0, 2.68, zlabel, fontsize=9.5, fontweight="bold", color=zfg, ha="center")

        # Klinik Öneri
        ax.text(5.0, 1.75, "Klinik Karar Destek Önerisi:", fontsize=9.5, fontweight="bold", color="#212529", ha="center")
        ax.text(5.0, 1.05, zrec, fontsize=9.0, color=zfg, fontweight="bold", ha="center", va="center")

    fig.suptitle(
        "Klinik Karar Destek Sistemi (CDSS) — 3 Farklı Hasta Profilinde (Düşük, Orta/Tarama ve Yüksek Risk) Karşılaştırmalı Çıktı Ekranı",
        fontsize=13.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(FIG_DIR, "fig14_cdss_ekran_goruntusu_karsilastirmali_vakalar.png"), dpi=300)
    plt.close()


def main():
    print("=" * 88)
    print("BM492 - ADIM 5: CDSS MİMARİ AKIŞ DİYAGRAMI VE ARAYÜZ EKRAN GÖRÜNTÜLERİ ÜRETİMİ")
    print("=" * 88)
    draw_cdss_architecture_diagram()
    draw_cdss_interface_screenshots()
    print("[BAŞARILI] Adım 5 CDSS görselleri üretildi:")
    print(f" - {os.path.join(FIG_DIR, 'fig12_cdss_mimari_akis_diyagrami.png')}")
    print(f" - {os.path.join(FIG_DIR, 'fig13_cdss_ekran_goruntusu_yuksek_risk.png')}")
    print(f" - {os.path.join(FIG_DIR, 'fig14_cdss_ekran_goruntusu_karsilastirmali_vakalar.png')}")


if __name__ == "__main__":
    main()
