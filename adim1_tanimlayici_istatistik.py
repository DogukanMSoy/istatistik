# -*- coding: utf-8 -*-
"""
BM492 Tıbbi İstatistik ve Tıp Bilişimine Giriş
Adım 1: Problem Çerçeveleme, Veri Seti Temini ve Tanımlayıcı İstatistikler (CRISP-DM 1-2)

Veri Seti: UCI Heart Disease - Cleveland Clinic Foundation (303 kayıt, 14 klinik değişken)
Kaynak: https://archive.ics.uci.edu/dataset/45/heart+disease
"""

import os
import urllib.request
import numpy as np
import pandas as pd

# 1. Dizin Yapısı ve Veri Kaynağı Tanımları
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

UCI_CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
)
RAW_DATA_PATH = os.path.join(DATA_DIR, "processed.cleveland.data")
CSV_DATA_PATH = os.path.join(DATA_DIR, "heart_cleveland_uci.csv")

COLUMNS = [
    "age",       # Yaş (yıl)
    "sex",       # Cinsiyet (1 = Erkek, 0 = Kadın)
    "cp",        # Göğüs ağrısı tipi (1: Tipik anjina, 2: Atipik anjina, 3: Anjinal olmayan ağrı, 4: Asemptomatik)
    "trestbps",  # İstirahat kan basıncı (mm Hg - hastaneye kabul sırasındaki)
    "chol",      # Serum kolesterol (mg/dl)
    "fbs",       # Açlık kan şekeri > 120 mg/dl (1 = Evet/Doğru, 0 = Hayır/Yanlış)
    "restecg",   # İstirahat elektrokardiyografi (EKG) sonuçları (0: Normal, 1: ST-T dalga anomalisi, 2: Sol ventrikül hipertrofisi)
    "thalach",   # Ulaşılan maksimum kalp hızı (atım/dk - bpm)
    "exang",     # Egzersize bağlı anjina (1 = Evet, 0 = Hayır)
    "oldpeak",   # Egzersizle indüklenen ST depresyonu (istirahate göre)
    "slope",     # Pik egzersiz ST segmentinin eğimi (1: Yukarı eğimli, 2: Düz, 3: Aşağı eğimli)
    "ca",        # Floroskopi ile renklendirilen ana damar sayısı (0-3)
    "thal",      # Talasemi / Miyokard perfüzyon sintigrafisi (3: Normal, 6: Sabit defekt, 7: Tersinir defekt)
    "num",       # Anjiyografik daralma derecesi (0: <%50 daralma [Sağlıklı], 1-4: >%50 daralma [Kalp Hastalığı])
]

CONTINUOUS_VARS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_VARS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "target"]

VARIABLE_LABELS = {
    "age": "Yaş (Yıl)",
    "trestbps": "İstirahat Kan Basıncı (mm Hg)",
    "chol": "Serum Kolesterol (mg/dL)",
    "thalach": "Maksimum Kalp Hızı (bpm)",
    "oldpeak": "ST Depresyonu (oldpeak)",
    "sex": "Cinsiyet",
    "cp": "Göğüs Ağrısı Tipi (cp)",
    "fbs": "Açlık Kan Şekeri > 120 mg/dL (fbs)",
    "restecg": "İstirahat EKG Sonucu (restecg)",
    "exang": "Egzersize Bağlı Anjina (exang)",
    "slope": "Pik Egzersiz ST Eğimi (slope)",
    "ca": "Floroskopi Ana Damar Sayısı (ca)",
    "thal": "Talyum Sintigrafisi (thal)",
    "target": "Hedef Değişken (Kalp Hastalığı Durumu)",
}

CATEGORY_MAPPINGS = {
    "sex": {0: "Kadın (0)", 1: "Erkek (1)"},
    "cp": {
        1: "Tipik Anjina (1)",
        2: "Atipik Anjina (2)",
        3: "Anjinal Olmayan Ağrı (3)",
        4: "Asemptomatik (4)",
    },
    "fbs": {0: "<= 120 mg/dL (0)", 1: "> 120 mg/dL (1)"},
    "restecg": {
        0: "Normal (0)",
        1: "ST-T Dalga Anomalisi (1)",
        2: "Sol Ventrikül Hipertrofisi (2)",
    },
    "exang": {0: "Hayır (0)", 1: "Evet (1)"},
    "slope": {1: "Yukarı Eğimli / Upsloping (1)", 2: "Düz / Flat (2)", 3: "Aşağı Eğimli / Downsloping (3)"},
    "ca": {0: "0 Damar", 1: "1 Damar", 2: "2 Damar", 3: "3 Damar"},
    "thal": {3: "Normal (3)", 6: "Sabit Defekt (6)", 7: "Tersinir Defekt (7)"},
    "target": {0: "Sağlıklı / Daralma <%50 (0)", 1: "Kalp Hastalığı / Daralma >%50 (1)"},
}


def download_dataset_if_needed() -> str:
    """UCI Machine Learning Repository'den Cleveland veri setini indirir."""
    if not os.path.exists(RAW_DATA_PATH) or os.path.getsize(RAW_DATA_PATH) == 0:
        print(f"[BİLGİ] Veri seti UCI sunucusundan indiriliyor: {UCI_CLEVELAND_URL}")
        urllib.request.urlretrieve(UCI_CLEVELAND_URL, RAW_DATA_PATH)
        print(f"[BAŞARILI] Ham veri kaydedildi: {RAW_DATA_PATH}")
    else:
        print(f"[BİLGİ] Ham veri dosyası mevcut: {RAW_DATA_PATH}")
    return RAW_DATA_PATH


def load_and_prepare_data() -> pd.DataFrame:
    """Ham veriyi okur, '?' ile gösterilen eksik değerleri NaN olarak işaretler ve ikili hedef değişkeni (target) üretir."""
    download_dataset_if_needed()
    df = pd.read_csv(RAW_DATA_PATH, header=None, names=COLUMNS, na_values="?")

    # İkili (Binary) klinik hedef değişken: 0 -> Sağlıklı (0), 1,2,3,4 -> Kalp Hastalığı (1)
    df["target"] = (df["num"] > 0).astype(int)

    # CSV olarak kaydet
    df.to_csv(CSV_DATA_PATH, index=False, encoding="utf-8")
    print(f"[BAŞARILI] İşlenmiş CSV veri seti kaydedildi: {CSV_DATA_PATH}")
    return df


def compute_continuous_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Sürekli değişkenler için kapsamlı biyoistatistiksel tanımlayıcı tablo üretir."""
    rows = []
    for col in CONTINUOUS_VARS:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1

        # Sağlıklı vs Hasta grup ortalamaları
        s_healthy = df.loc[df["target"] == 0, col].dropna()
        s_disease = df.loc[df["target"] == 1, col].dropna()

        rows.append(
            {
                "Değişken Kodu": col,
                "Klinik Tanım": VARIABLE_LABELS[col],
                "N (Geçerli)": int(s.count()),
                "Eksik (n)": int(df[col].isna().sum()),
                "Ortalama (Mean)": round(s.mean(), 2),
                "Std. Sapma (SD)": round(s.std(), 2),
                "Medyan (Median)": round(s.median(), 2),
                "Çeyrekler Açıklığı (IQR)": round(iqr, 2),
                "Min": round(s.min(), 2),
                "Q1 (%25)": round(q1, 2),
                "Q3 (%75)": round(q3, 2),
                "Max": round(s.max(), 2),
                "Çarpıklık (Skewness)": round(s.skew(), 2),
                "Basıklık (Kurtosis)": round(s.kurt(), 2),
                "Sağlıklı (0) Ort±SS": f"{s_healthy.mean():.2f} ± {s_healthy.std():.2f}",
                "Hasta (1) Ort±SS": f"{s_disease.mean():.2f} ± {s_disease.std():.2f}",
            }
        )
    return pd.DataFrame(rows)


def compute_categorical_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Kategorik değişkenler için frekans (n), yüzde (%) ve hastalık grubuna göre dağılım tablosu üretir."""
    rows = []
    total_n = len(df)
    for col in CATEGORICAL_VARS:
        missing_n = int(df[col].isna().sum())
        valid_s = df[col].dropna().astype(int)
        counts = valid_s.value_counts().sort_index()

        for val, count in counts.items():
            label = CATEGORY_MAPPINGS.get(col, {}).get(val, str(val))
            pct_total = (count / total_n) * 100
            pct_valid = (count / len(valid_s)) * 100

            if col != "target":
                sub = df[df[col] == val]
                n_healthy = int((sub["target"] == 0).sum())
                n_disease = int((sub["target"] == 1).sum())
                disease_rate = (n_disease / count) * 100 if count > 0 else 0.0
                group_dist = f"Sağlıklı: {n_healthy} ({100 - disease_rate:.1f}%) | Hasta: {n_disease} ({disease_rate:.1f}%)"
            else:
                group_dist = "-"

            rows.append(
                {
                    "Değişken Kodu": col,
                    "Klinik Tanım": VARIABLE_LABELS[col],
                    "Kategori": label,
                    "Frekans (n)": int(count),
                    "Toplam Yüzde (%)": round(pct_total, 2),
                    "Geçerli Yüzde (%)": round(pct_valid, 2),
                    "Eksik Gözlem (n)": missing_n,
                    "Grup İçi Dağılım (Sağlıklı vs Hasta)": group_dist,
                }
            )
    return pd.DataFrame(rows)


def main():
    print("=" * 80)
    print("BM492 - ADIM 1: VERİ SETİ TEMİNİ VE TANIMLAYICI İSTATİSTİKLER")
    print("=" * 80)

    df = load_and_prepare_data()

    print(f"\n1. VERİ SETİ GENEL ÖZETİ:")
    print(f"   - Toplam Gözlem (Kayıt) Sayısı : {len(df)}")
    print(f"   - Ham Değişken Sayısı          : {len(COLUMNS)} (13 bağımsız klinik özellik + 1 hedef)")
    print(f"   - Eksik Değer İçeren Gözlem    : {df.isna().any(axis=1).sum()} kayıt "
          f"(ca: {df['ca'].isna().sum()} eksik, thal: {df['thal'].isna().sum()} eksik)")
    print(f"   - Hedef Sınıf Dağılımı         : Sağlıklı (0) = {(df['target'] == 0).sum()} (%{100*(df['target']==0).mean():.2f}), "
          f"Kalp Hastalığı (1) = {(df['target'] == 1).sum()} (%{100*(df['target']==1).mean():.2f})")

    cont_df = compute_continuous_stats(df)
    cat_df = compute_categorical_stats(df)

    # Çıktıları CSV olarak kaydet
    cont_csv_path = os.path.join(OUTPUT_DIR, "adim1_surekli_degiskenler_istatistik.csv")
    cat_csv_path = os.path.join(OUTPUT_DIR, "adim1_kategorik_degiskenler_istatistik.csv")
    cont_df.to_csv(cont_csv_path, index=False, encoding="utf-8-sig")
    cat_df.to_csv(cat_csv_path, index=False, encoding="utf-8-sig")

    print("\n2. SÜREKLİ DEĞİŞKENLERİN TANIMLAYICI İSTATİSTİKLERİ:")
    print(cont_df.to_string(index=False))

    print("\n3. KATEGORİK DEĞİŞKENLERİN FREKANS VE YÜZDE DAĞILIMLARI:")
    print(cat_df.to_string(index=False))

    print("\n[TAMAMLANDI] Tablolar 'outputs/' klasörüne kaydedildi:")
    print(f" - {cont_csv_path}")
    print(f" - {cat_csv_path}")


if __name__ == "__main__":
    main()

