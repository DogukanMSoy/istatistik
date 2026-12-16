# -*- coding: utf-8 -*-
"""
BM492 Tıbbi İstatistik ve Tıp Bilişimine Giriş
Adım 5: Kardiyovasküler Hastalık Riski Klinik Karar Destek Sistemi (CDSS) Web Uygulaması

Çalıştırma Komutu:
    streamlit run app_cdss.py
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
import streamlit as st

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")

st.set_page_config(
    page_title="Kardiyovasküler CDSS | BM492",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_models_and_config():
    """Eğitilmiş Random Forest, Baz Modeller ve Adım 4 optimal kesim noktalarını yükler."""
    rf_model = joblib.load(os.path.join(MODEL_DIR, "random_forest_best.pkl"))
    dt_model = joblib.load(os.path.join(MODEL_DIR, "decision_tree_gini_best.pkl"))
    lr_13_model = joblib.load(os.path.join(MODEL_DIR, "logistic_regression_13feat.pkl"))

    with open(os.path.join(OUTPUT_DIR, "adim4_tani_testi_ozeti.json"), "r", encoding="utf-8") as f:
        diag_summary = json.load(f)

    fi_df = pd.read_csv(os.path.join(OUTPUT_DIR, "adim3_degisken_onemi.csv"))
    return rf_model, dt_model, lr_13_model, diag_summary, fi_df


# Örnek Klinik Vaka Şablonları (Sunum Demosu İçin Tek Tıkla Yükleme)
PRESET_CASES = {
    "Özel Hasta Girişi (Varsayılan Orta Profil)": {
        "age": 54, "sex": 1, "cp": 3, "trestbps": 130, "chol": 240, "fbs": 0,
        "restecg": 0, "thalach": 152, "exang": 0, "oldpeak": 0.8, "slope": 1, "ca": 0, "thal": 3,
    },
    "Olgu 1 — Düşük Riskli Poliklinik Hastası (44Y Kadın, Atipik Ağrı)": {
        "age": 44, "sex": 0, "cp": 2, "trestbps": 118, "chol": 210, "fbs": 0,
        "restecg": 0, "thalach": 172, "exang": 0, "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3,
    },
    "Olgu 2 — Sınırda / Orta Riskli Tarama Hastası (58Y Erkek, Floroskopi 1 Damar, SVH)": {
        "age": 58, "sex": 1, "cp": 3, "trestbps": 140, "chol": 245, "fbs": 1,
        "restecg": 2, "thalach": 158, "exang": 0, "oldpeak": 0.4, "slope": 2, "ca": 1, "thal": 3,
    },
    "Olgu 3 — Yüksek Riskli Koroner Arter Hastası (62Y Erkek, Asemptomatik, Efor Anjinası+)": {
        "age": 62, "sex": 1, "cp": 4, "trestbps": 150, "chol": 276, "fbs": 1,
        "restecg": 2, "thalach": 122, "exang": 1, "oldpeak": 2.6, "slope": 2, "ca": 2, "thal": 7,
    },
}

FEATURE_ORDER = [
    "age", "trestbps", "chol", "thalach", "oldpeak",
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"
]


def evaluate_patient_risk_factors(patient_dict: dict) -> list:
    """Hastanın klinik değerlerini sağlıklı referans eşikleriyle karşılaştırarak bireysel risk açıklaması üretir."""
    findings = []
    if patient_dict["cp"] == 4:
        findings.append(("🔴 Göğüs Ağrısı Tipi: Asemptomatik (cp=4)", "Cleveland kohortunda asemptomatik başvuruların %72.9'unda anlamlı koroner darlık saptanmıştır (En yüksek MDI önem değişkeni: %18.31)."))
    elif patient_dict["cp"] == 1:
        findings.append(("🟠 Göğüs Ağrısı Tipi: Tipik Anjina (cp=1)", "Eforla tetiklenen substernal tipik anjinal semptom."))
    else:
        findings.append(("🟢 Göğüs Ağrısı Tipi: Atipik / Anjinal Olmayan Ağrı", "Düşük-orta koroner darlık prevalansı (%18–%21)."))

    if patient_dict["thal"] == 7:
        findings.append(("🔴 Talyum Sintigrafisi: Tersinir Defekt / İskemi (thal=7)", "Miyokard perfüzyon sintigrafisinde efor iskemisi bulgusu (%76.1 hastalık prevalansı; MDI önemi: %17.46)."))
    elif patient_dict["thal"] == 6:
        findings.append(("🟠 Talyum Sintigrafisi: Sabit Defekt (thal=6)", "Geçirilmiş miyokard hasarı / skar dokusu ile uyumlu (%66.7 hastalık prevalansı)."))
    else:
        findings.append(("🟢 Talyum Sintigrafisi: Normal Kanlanma (thal=3)", "Normal miyokard perfüzyonu (%77.7 sağlıklı oranı)."))

    if patient_dict["oldpeak"] >= 1.5:
        findings.append((f"🔴 ST Segment Çökmesi: {patient_dict['oldpeak']:.1f} mm (oldpeak >= 1.5 mm)", "Eforla belirgin subendokardiyal iskemi yanıtı (Hasta grubu ortalaması: 1.57 mm)."))
    elif patient_dict["oldpeak"] >= 0.8:
        findings.append((f"🟠 ST Segment Çökmesi: {patient_dict['oldpeak']:.1f} mm (Sınırda)", "Hafif-orta düzeyde ST depresyonu; ST eğimi ile birlikte değerlendirilmelidir."))
    else:
        findings.append((f"🟢 ST Segment Çökmesi: {patient_dict['oldpeak']:.1f} mm (Normal)", "Anlamlı ST depresyonu saptanmadı."))

    if patient_dict["ca"] >= 1:
        findings.append((f"🔴 Floroskopi Ana Damar Tutulumu: {patient_dict['ca']} Damar", f"Floroskopide {patient_dict['ca']} ana koroner damarda kalsifikasyon/darlık (%67.7–%85.0 KAH riski; MDI önemi: %11.76)."))
    else:
        findings.append(("🟢 Floroskopi Ana Damar Sayısı: 0 Damar", "Floroskopide görünür ana damar kalsifikasyonu yok."))

    if patient_dict["thalach"] < 140:
        findings.append((f"🔴 Maksimum Kalp Hızı: {patient_dict['thalach']} bpm (< 140 bpm)", "Kronotropik yetersizlik bulgusu (Hasta grubu ortalaması: 139.3 bpm vs Sağlıklı: 158.4 bpm)."))
    else:
        findings.append((f"🟢 Maksimum Kalp Hızı: {patient_dict['thalach']} bpm (Yeterli Yanıt)", "Efor testinde yeterli kronotropik kalp hızı yanıtı."))

    if patient_dict["exang"] == 1:
        findings.append(("🔴 Egzersiz Anjinası: Pozitif (exang=1)", "Efor sırasında göğüs ağrısı gelişimi KAH olasılığını 7.40 kat (OR=7.40, p<0.001) artırmaktadır."))

    if patient_dict["trestbps"] >= 140:
        findings.append((f"🟠 İstirahat Kan Basıncı: {patient_dict['trestbps']} mm Hg (>= 140 mm Hg)", "Sistolik hipertansiyon vasküler endotel yükünü artırmaktadır."))

    if patient_dict["chol"] >= 240:
        findings.append((f"🟠 Serum Kolesterol: {patient_dict['chol']} mg/dL (>= 240 mg/dL)", "Hiperkolesterolemi (aterosklerotik plak risk faktörü)."))

    return findings


def plot_risk_gauge(prob_rf: float, c_clin: float, c_youden: float):
    """Hastanın risk olasılığını klinik kesim noktalarıyla (c_tarama ve c*_Youden) yatay bar üzerinde görselleştirir."""
    fig, ax = plt.subplots(figsize=(9.5, 2.1))

    # Arka plan risk zonları
    ax.barh([0], [c_clin * 100], left=[0], color="#2ca25f", alpha=0.30, height=0.55, label=f"Düşük Risk (<%{c_clin*100:.1f} | %100 NPV)")
    ax.barh([0], [(c_youden - c_clin) * 100], left=[c_clin * 100], color="#feb24c", alpha=0.40, height=0.55, label=f"Orta/Tarama Zonu (%{c_clin*100:.1f}–%{c_youden*100:.1f})")
    ax.barh([0], [100 - c_youden * 100], left=[c_youden * 100], color="#de2d26", alpha=0.30, height=0.55, label=f"Yüksek Risk (>=%{c_youden*100:.1f} | %96.4 Duyarlılık)")

    # Hastanın skoru
    bar_color = "#2ca25f" if prob_rf < c_clin else ("#f16913" if prob_rf < c_youden else "#cb181d")
    ax.barh([0], [prob_rf * 100], color=bar_color, edgecolor="black", height=0.28)
    ax.scatter([prob_rf * 100], [0], color="black", s=90, zorder=5)
    ax.text(
        min(94, max(6, prob_rf * 100)),
        0.34,
        f"Hasta Risk Olasılığı: %{prob_rf*100:.1f}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color=bar_color,
    )

    ax.axvline(c_clin * 100, color="#d95f02", linestyle="--", linewidth=1.8)
    ax.axvline(c_youden * 100, color="#a50f15", linestyle="-.", linewidth=1.8)

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.45, 0.65)
    ax.set_yticks([])
    ax.set_xlabel("Koroner Arter Hastalığı (>%50 Darlık) Tahmini Olasılığı (%)", fontsize=10, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.58), ncol=3, fontsize=8.5, frameon=True)
    plt.tight_layout()
    return fig


def main():
    rf_model, dt_model, lr_13_model, diag_summary, fi_df = load_models_and_config()
    c_clin = float(diag_summary["clinical_screening_threshold"])
    c_youden = float(diag_summary["youden_optimal_threshold"])

    # Üst Başlık ve Zorunlu Tıbbi Uyarı Bannerı
    st.title("🫀 Kardiyovasküler Hastalık Riski Tahmini — Klinik Karar Destek Sistemi (CDSS)")
    st.caption(
        "**BM492 Tıbbi İstatistik ve Tıp Bilişimine Giriş Dönem Projesi** | "
        "Algoritma: Optimize Random Forest ($N_{estimators}=50, max\\_depth=5$, Test ROC-AUC = $0.9621$)"
    )

    st.warning(
        "⚠️ **TIBBİ VE HUKUKİ SORUMLULUK UYARISI:** Bu uygulama **kesin tıbbi tanı koymaz**; yalnızca hekimlerin "
        "ve sağlık profesyonellerinin klinik karar süreçlerini desteklemek amacıyla geliştirilmiş bir **Klinik Karar "
        "Destek Sistemi (CDSS)** prototipidir. Nihai tanı, tetkik ve tedavi kararı hastayı muayene eden sorumlu hekime aittir."
    )

    # Sol Yan Menü: Örnek Vaka Seçimi ve Sistem Akış Özeti
    st.sidebar.header("🩺 Klinik Vaka Seçimi (GİRDİ)")
    selected_preset = st.sidebar.selectbox(
        "Hızlı Demo Vaka Şablonu Seçin:",
        list(PRESET_CASES.keys()),
        index=0,
    )
    preset = PRESET_CASES[selected_preset]

    st.sidebar.markdown("---")
    st.sidebar.subheader("🔄 CDSS Çalışma Mimarisi")
    st.sidebar.info(
        "1️⃣ **GİRDİ:** 13 Demografik, Laboratuvar ve Efor Testi Parametresi\n\n"
        "2️⃣ **İŞLEME / ANALİZ:** Random Forest (50 Karar Ağacı Oylaması) + Optimal Kesim Noktası ($c^*=0.4783$, $c_{tarama}=0.3699$)\n\n"
        "3️⃣ **ÇIKTI:** KAH Olasılığı (%P), 3 Kademeli Risk Sınıfı, Hasta Bazlı Faktör Analizi\n\n"
        "4️⃣ **SUNUM:** Hekim Karar Destek Paneli ve Sevk Önerisi"
    )

    # Sekmeli Yapı
    tab1, tab2, tab3 = st.tabs([
        "🏥 1. Hasta Veri Girişi ve CDSS Karar Destek Çıktısı",
        "📐 2. CDSS Sistem Mimarisi (Girdi → İşleme → Çıktı → Sunum)",
        "📊 3. Model Performansı ve Biyoistatistiksel Doğrulama",
    ])

    with tab1:
        st.subheader("1️⃣ GİRDİ: Hastanın Klinik, Laboratuvar ve Efor Testi Bulguları")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### A. Demografik & Vital Bulgular")
            age = st.slider("Yaş (`age` - Yıl)", min_value=20, max_value=90, value=int(preset["age"]))
            sex = st.selectbox(
                "Cinsiyet (`sex`)",
                options=[0, 1],
                format_func=lambda x: "Erkek (1)" if x == 1 else "Kadın (0)",
                index=int(preset["sex"]),
            )
            trestbps = st.slider(
                "İstirahat Sistolik Kan Basıncı (`trestbps` - mm Hg)",
                min_value=85, max_value=210, value=int(preset["trestbps"]),
            )
            cp = st.selectbox(
                "Göğüs Ağrısı Tipi (`cp`)",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "1 - Tipik Anjina",
                    2: "2 - Atipik Anjina",
                    3: "3 - Anjinal Olmayan Ağrı",
                    4: "4 - Asemptomatik (Sessiz İskemi)",
                }[x],
                index=[1, 2, 3, 4].index(int(preset["cp"])),
            )

        with col2:
            st.markdown("##### B. Laboratuvar & İstirahat EKG")
            chol = st.slider(
                "Serum Kolesterol (`chol` - mg/dL)",
                min_value=100, max_value=580, value=int(preset["chol"]),
            )
            fbs = st.selectbox(
                "Açlık Kan Şekeri > 120 mg/dL (`fbs`)",
                options=[0, 1],
                format_func=lambda x: "Evet: > 120 mg/dL (1)" if x == 1 else "Hayır: <= 120 mg/dL (0)",
                index=int(preset["fbs"]),
            )
            restecg = st.selectbox(
                "İstirahat EKG Sonucu (`restecg`)",
                options=[0, 1, 2],
                format_func=lambda x: {
                    0: "0 - Normal",
                    1: "1 - ST-T Dalga Anomalisi",
                    2: "2 - Sol Ventrikül Hipertrofisi (Estes)",
                }[x],
                index=int(preset["restecg"]),
            )
            exang = st.selectbox(
                "Egzersize Bağlı Anjina (`exang`)",
                options=[0, 1],
                format_func=lambda x: "Evet: Eforda Göğüs Ağrısı Var (1)" if x == 1 else "Hayır: Yok (0)",
                index=int(preset["exang"]),
            )

        with col3:
            st.markdown("##### C. Eforlu EKG, Floroskopi & Sintigrafi")
            thalach = st.slider(
                "Ulaşılan Maksimum Kalp Hızı (`thalach` - bpm)",
                min_value=65, max_value=210, value=int(preset["thalach"]),
            )
            oldpeak = st.slider(
                "Egzersiz ST Depresyonu (`oldpeak` - mm)",
                min_value=0.0, max_value=6.5, value=float(preset["oldpeak"]), step=0.1,
            )
            slope = st.selectbox(
                "Pik Efor ST Segment Eğimi (`slope`)",
                options=[1, 2, 3],
                format_func=lambda x: {
                    1: "1 - Yukarı Eğimli (Upsloping)",
                    2: "2 - Düz (Flat)",
                    3: "3 - Aşağı Eğimli (Downsloping)",
                }[x],
                index=[1, 2, 3].index(int(preset["slope"])),
            )
            ca = st.selectbox(
                "Floroskopide Boyanan Ana Damar Sayısı (`ca`)",
                options=[0, 1, 2, 3],
                format_func=lambda x: f"{x} Ana Koroner Damar",
                index=int(preset["ca"]),
            )
            thal = st.selectbox(
                "Talyum-201 Miyokard Sintigrafisi (`thal`)",
                options=[3, 6, 7],
                format_func=lambda x: {
                    3: "3 - Normal Kanlanma",
                    6: "6 - Sabit Defekt (Skar / Enfarktüs)",
                    7: "7 - Tersinir Defekt (Reversible İskemi)",
                }[x],
                index=[3, 6, 7].index(int(preset["thal"])),
            )

        # 2. İŞLEME / ANALİZ: Model Girdi Matrisinin Oluşturulması ve Tahmin
        patient_dict = {
            "age": age, "trestbps": trestbps, "chol": chol, "thalach": thalach, "oldpeak": oldpeak,
            "sex": sex, "cp": cp, "fbs": fbs, "restecg": restecg, "exang": exang,
            "slope": slope, "ca": ca, "thal": thal,
        }
        X_input = pd.DataFrame([patient_dict])[FEATURE_ORDER]

        prob_rf = float(rf_model.predict_proba(X_input)[0, 1])
        prob_dt = float(dt_model.predict_proba(X_input)[0, 1])
        prob_lr = float(lr_13_model.predict_proba(X_input)[0, 1])

        # Ağaçların bireysel oy oranı (50 ağaç içinden kaç tanesi >0.50 verdi?)
        x_arr = X_input.to_numpy()
        tree_probs = np.array([est.predict_proba(x_arr)[0, 1] for est in rf_model.estimators_])
        positive_trees = int(np.sum(tree_probs >= 0.50))
        total_trees = len(rf_model.estimators_)

        st.markdown("---")
        st.subheader("2️⃣ İŞLEME / ANALİZ & 3️⃣ ÇIKTI: Klinik Risk Tahmini ve Karar Destek Raporu")

        # Risk Sınıfı Belirleme (Adım 4 Optimal Kesim Noktalarına Göre)
        if prob_rf < c_clin:
            risk_level = "DÜŞÜK RİSK (Güvenli Dışlama / Rule-Out Zonu)"
            risk_color = "success"
            clinical_action = (
                f"Hastanın tahmini KAH olasılığı (**%{prob_rf*100:.1f}**), klinik tarama eşiğinin (**%{c_clin*100:.2f}**) altındadır. "
                "Test setinde bu eşik altında **Negatif Belirleyicilik P(NB) = %100.0 (Yanlış Negatif = 0)** olarak doğrulanmıştır. "
                "İnvaziv koroner anjiyografi ilk aşamada önerilmez; kardiyovasküler koruyucu yaşam tarzı izlemi uygundur."
            )
        elif prob_rf < c_youden:
            risk_level = "ORTA / SINIRDA RİSK (Klinik Tarama & İleri Non-İnvaziv Tetkik Zonu)"
            risk_color = "warning"
            clinical_action = (
                f"Hastanın tahmini KAH olasılığı (**%{prob_rf*100:.1f}**), sıfır yanlış negatif tarama eşiği (**%{c_clin*100:.2f}**) "
                f"ile Youden optimal tanı eşiği (**%{c_youden*100:.2f}**) arasındaki gri zondadır. "
                "Yanlış negatif (hastayı gözden kaçırma) riskini önlemek adına hastanın **kardiyoloji polikliniğinde "
                "BT koroner anjiyografi veya stres görüntüleme** ile ileri değerlendirilmesi önerilir."
            )
        else:
            risk_level = "YÜKSEK RİSK (Anlamlı Koroner Arter Darlığı [>%50] Şüphesi)"
            risk_color = "error"
            clinical_action = (
                f"Hastanın tahmini KAH olasılığı (**%{prob_rf*100:.1f}**), Youden optimal tanı eşiğinin (**%{c_youden*100:.2f}**) üzerindedir. "
                "Bu eşik üzerinde modelin **Duyarlılığı %96.43, Özgüllüğü %90.91, Pozitif Belirleyiciliği %90.00 ve DOR = 270.0**'dır. "
                "Hastanın öncelikli olarak **kardiyoloji uzmanına yönlendirilmesi ve invaziv koroner anjiyografi açısından değerlendirilmesi** önerilir."
            )

        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Random Forest KAH Riski", f"%{prob_rf * 100:.1f}", f"Eşik c* = %{c_youden*100:.1f}")
        m_col2.metric("Topluluk Ağaç Oylaması", f"{positive_trees} / {total_trees} Ağaç", f"Ort. Olasılık: {prob_rf:.3f}")
        m_col3.metric("Baz Model 1: Lojistik Regresyon", f"%{prob_lr * 100:.1f}", f"Fark: %{(prob_rf - prob_lr)*100:+.1f}")
        m_col4.metric("Baz Model 2: CART Karar Ağacı", f"%{prob_dt * 100:.1f}", f"Fark: %{(prob_rf - prob_dt)*100:+.1f}")

        if risk_color == "success":
            st.success(f"### 🟢 Karar Destek Sınıfı: {risk_level}\n{clinical_action}")
        elif risk_color == "warning":
            st.warning(f"### 🟠 Karar Destek Sınıfı: {risk_level}\n{clinical_action}")
        else:
            st.error(f"### 🔴 Karar Destek Sınıfı: {risk_level}\n{clinical_action}")

        # Risk Gauge Grafiği
        st.pyplot(plot_risk_gauge(prob_rf, c_clin, c_youden))

        # 4. KULLANICIYA SUNUM: Hasta Bazlı Risk Faktörü Yorumu
        st.subheader("4️⃣ KULLANICIYA SUNUM: Hasta Bazlı Klinik Parametre Değerlendirmesi")
        findings = evaluate_patient_risk_factors(patient_dict)
        f_col1, f_col2 = st.columns(2)
        for i, (head_txt, body_txt) in enumerate(findings):
            target_col = f_col1 if i % 2 == 0 else f_col2
            with target_col:
                st.markdown(f"**{head_txt}**  \n<span style='font-size:0.92em; color:#444;'>{body_txt}</span>", unsafe_allow_html=True)

    with tab2:
        st.subheader("📐 Klinik Karar Destek Sistemi (CDSS) Mimari Akış Diyagramı")
        st.markdown(
            "Rehberde belirtilen **Girdi → İşleme/Analiz → Çıktı → Kullanıcıya Sunum** bilgi sistemi mimarisi aşağıda gösterilmiştir:"
        )
        fig12_path = os.path.join(FIG_DIR, "fig12_cdss_mimari_akis_diyagrami.png")
        if os.path.exists(fig12_path):
            st.image(fig12_path, caption="Şekil 12: Kardiyovasküler CDSS Girdi → İşleme/Analiz → Çıktı → Kullanıcıya Sunum Akış Diyagramı", use_container_width=True)

    with tab3:
        st.subheader("📊 Model Doğrulama, Değişken Önemi ve Tanı Testi Performansı (Test Seti, n = 61)")
        c_left, c_right = st.columns(2)
        with c_left:
            fig10_path = os.path.join(FIG_DIR, "fig10_roc_egrisi_ve_auc_karsilastirma.png")
            if os.path.exists(fig10_path):
                st.image(fig10_path, caption="ROC Eğrisi (AUC = 0.9621) ve Precision-Recall Eğrisi", use_container_width=True)
        with c_right:
            fig7_path = os.path.join(FIG_DIR, "fig7_degisken_onemi_feature_importance.png")
            if os.path.exists(fig7_path):
                st.image(fig7_path, caption="Random Forest Değişken Önemi (Gini MDI & Permütasyon)", use_container_width=True)

        fig9_path = os.path.join(FIG_DIR, "fig9_karisiklik_matrisleri_karsilastirma.png")
        if os.path.exists(fig9_path):
            st.image(fig9_path, caption="Altın Standart (Koroner Anjiyografi) Karşısında Karışıklık Matrisleri", use_container_width=True)

    st.markdown("---")
    st.caption(
        "🔒 **Etik ve KVKK Bildirimi:** Bu prototip gerçek hasta verisi kaydetmez; anonimleştirilmiş açık erişimli "
        "UCI Cleveland Heart Disease veri seti ile eğitilmiştir. Yalnızca eğitim ve klinik karar destek amaçlıdır."
    )


if __name__ == "__main__":
    main()
