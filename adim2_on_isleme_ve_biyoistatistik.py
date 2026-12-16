# -*- coding: utf-8 -*-
"""
BM492 Tıbbi İstatistik ve Tıp Bilişimine Giriş
Adım 2: Veri Ön İşleme ve Biyoistatistiksel Analiz (CRISP-DM 3-4)

Kapsam:
1. Eksik değer analizi ve veri sızıntısız (leakage-free) tamamlama (Imputation)
2. Aykırı değer (Outlier) tespiti (IQR ve Z-Skoru yöntemleri)
3. Veri görselleştirme (Sınıf dağılımı, Histogram+KDE, Boxplot, Kategorik risk grafikleri)
4. Korelasyon analizi (Pearson ve Spearman korelasyon matrisleri + Isı haritası)
5. Biyoistatistiksel Hipotez Testleri:
   - Sürekli değişkenler: Shapiro-Wilk normalite, Levene varyans homojenliği,
     Bağımsız Örneklem t-Testi, Mann-Whitney U Testi, Cohen's d etki büyüklüğü
   - Kategorik değişkenler: Pearson Ki-Kare (Chi-Square) testi, Cramér's V, Odds Ratio (2x2)
6. Kategorik değişken dönüşümü (One-Hot Encoding), Sürekli değişken ölçekleme (Z-Score & Min-Max)
7. %80 Eğitim / %20 Test Stratified bölünmesi (Veri sızıntısını önlemek için tüm
   imputation ve ölçekleme parametreleri yalnızca Eğitim seti üzerinde fit edilmiştir).
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Görsel stil ayarları
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", palette="muted")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

CSV_DATA_PATH = os.path.join(DATA_DIR, "heart_cleveland_uci.csv")

CONTINUOUS_VARS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_VARS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NOMINAL_OHE_VARS = ["cp", "restecg", "slope", "thal"]  # Çok kategorili nominal/ordinal değişkenler

VARIABLE_LABELS = {
    "age": "Yaş (Yıl)",
    "trestbps": "İstirahat Kan Basıncı (mm Hg)",
    "chol": "Serum Kolesterol (mg/dL)",
    "thalach": "Maksimum Kalp Hızı (bpm)",
    "oldpeak": "ST Depresyonu (mm)",
    "sex": "Cinsiyet (0:Kadın, 1:Erkek)",
    "cp": "Göğüs Ağrısı Tipi (cp)",
    "fbs": "Açlık Kan Şekeri >120 mg/dL",
    "restecg": "İstirahat EKG (restecg)",
    "exang": "Egzersiz Anjinası (exang)",
    "slope": "Pik Efor ST Eğimi (slope)",
    "ca": "Floroskopi Damar Sayısı (ca)",
    "thal": "Talyum Sintigrafisi (thal)",
    "target": "Kalp Hastalığı Tanısı (target)",
}


def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Tüm değişkenler için eksik değer sayılarını, oranlarını ve klinik tamamlama stratejisini raporlar."""
    rows = []
    n_total = len(df)
    for col in df.columns:
        if col == "num":
            continue
        n_miss = int(df[col].isna().sum())
        pct_miss = (n_miss / n_total) * 100
        if col in CONTINUOUS_VARS:
            vtype = "Sürekli (Sayısal)"
            strategy = "Medyan (Eğitim setinden fit edilir)"
        elif col in ["ca", "thal"]:
            vtype = "Kategorik / Kesikli"
            strategy = "Medyan / Mod (Eğitim setinden fit edilir)"
        else:
            vtype = "Kategorik"
            strategy = "Mod / En Sık Değer (Eğitim setinden fit edilir)"

        rows.append(
            {
                "Değişken": col,
                "Klinik Tanım": VARIABLE_LABELS.get(col, col),
                "Değişken Tipi": vtype,
                "Geçerli Gözlem (n)": n_total - n_miss,
                "Eksik Gözlem (n)": n_miss,
                "Eksik Oranı (%)": round(pct_miss, 2),
                "Tamamlama (Imputation) Yöntemi": strategy if n_miss > 0 else "Eksik Yok (Tam Veri)",
            }
        )
    miss_df = pd.DataFrame(rows)
    miss_df.to_csv(os.path.join(OUTPUT_DIR, "adim2_eksik_deger_analizi.csv"), index=False, encoding="utf-8-sig")
    return miss_df


def detect_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Sürekli değişkenlerde IQR (1.5*IQR) ve Z-skoru (|Z|>3) yöntemleriyle aykırı değer tespiti yapar."""
    rows = []
    for col in CONTINUOUS_VARS:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        iqr_outliers = s[(s < lower_bound) | (s > upper_bound)]
        z_scores = np.abs(stats.zscore(s))
        z_outliers = s[z_scores > 3.0]

        rows.append(
            {
                "Değişken": col,
                "Klinik Tanım": VARIABLE_LABELS[col],
                "Q1 (%25)": round(q1, 2),
                "Medyan": round(s.median(), 2),
                "Q3 (%75)": round(q3, 2),
                "IQR": round(iqr, 2),
                "Alt Sınır (Q1 - 1.5*IQR)": round(lower_bound, 2),
                "Üst Sınır (Q3 + 1.5*IQR)": round(upper_bound, 2),
                "IQR Aykırı Gözlem Sayısı (n)": int(len(iqr_outliers)),
                "IQR Aykırı Oranı (%)": round((len(iqr_outliers) / len(s)) * 100, 2),
                "IQR Aykırı Değerler": ", ".join(map(lambda x: str(round(x, 1)), sorted(iqr_outliers.tolist()))) if len(iqr_outliers) > 0 else "Yok",
                "|Z| > 3 Aykırı Sayısı (n)": int(len(z_outliers)),
                "Klinik Karar": (
                    "Gerçek patolojik uç değer (korundu; Random Forest aykırı değerlere dayanıklıdır)"
                    if len(iqr_outliers) > 0
                    else "Aykırı değer yok"
                ),
            }
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(OUTPUT_DIR, "adim2_aykiri_deger_analizi.csv"), index=False, encoding="utf-8-sig")
    return out_df


def run_hypothesis_tests_continuous(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sağlıklı (target=0) ve Kalp Hastalığı (target=1) grupları arasında sürekli değişkenler için:
    - Shapiro-Wilk normalite testi
    - Levene varyans homojenliği testi
    - Bağımsız örneklem t-testi (Welch / Student)
    - Mann-Whitney U testi
    - Cohen's d etki büyüklüğü
    analizlerini gerçekleştirir.
    """
    rows = []
    for col in CONTINUOUS_VARS:
        g0 = df.loc[df["target"] == 0, col].dropna()
        g1 = df.loc[df["target"] == 1, col].dropna()

        # 1. Normalite testi (Shapiro-Wilk)
        shapiro_stat0, shapiro_p0 = stats.shapiro(g0)
        shapiro_stat1, shapiro_p1 = stats.shapiro(g1)
        is_normal = (shapiro_p0 > 0.05) and (shapiro_p1 > 0.05)

        # 2. Varyans homojenliği (Levene)
        levene_stat, levene_p = stats.levene(g0, g1)
        equal_var = levene_p > 0.05

        # 3. Bağımsız Örneklem t-Testi
        t_stat, t_p = stats.ttest_ind(g0, g1, equal_var=equal_var)

        # 4. Mann-Whitney U Testi
        u_stat, u_p = stats.mannwhitneyu(g0, g1, alternative="two-sided")

        # 5. Etki Büyüklüğü (Cohen's d)
        nx, ny = len(g0), len(g1)
        pooled_sd = np.sqrt(((nx - 1) * g0.var(ddof=1) + (ny - 1) * g1.var(ddof=1)) / (nx + ny - 2))
        cohens_d = (g1.mean() - g0.mean()) / pooled_sd

        # Seçilen birincil test ve p-değeri
        primary_test = "Bağımsız Örneklem t-Testi" if is_normal else "Mann-Whitney U Testi"
        primary_p = t_p if is_normal else u_p

        rows.append(
            {
                "Değişken": col,
                "Klinik Tanım": VARIABLE_LABELS[col],
                "Sağlıklı (0) Ort±SS": f"{g0.mean():.2f} ± {g0.std():.2f}",
                "Sağlıklı (0) Medyan (IQR)": f"{g0.median():.2f} ({g0.quantile(0.75)-g0.quantile(0.25):.2f})",
                "Hasta (1) Ort±SS": f"{g1.mean():.2f} ± {g1.std():.2f}",
                "Hasta (1) Medyan (IQR)": f"{g1.median():.2f} ({g1.quantile(0.75)-g1.quantile(0.25):.2f})",
                "Shapiro p (Grup 0 / 1)": f"{shapiro_p0:.4f} / {shapiro_p1:.4f}",
                "Normal Dağılım?": "Evet" if is_normal else "Hayır",
                "Levene p (Varyans)": round(levene_p, 4),
                "t-İstatistiği": round(t_stat, 4),
                "t-Testi p-Değeri": f"{t_p:.4e}" if t_p < 0.0001 else f"{t_p:.4f}",
                "Mann-Whitney U": round(u_stat, 1),
                "Mann-Whitney p-Değeri": f"{u_p:.4e}" if u_p < 0.0001 else f"{u_p:.4f}",
                "Cohen's d (Etki Büyüklüğü)": round(cohens_d, 3),
                "Önerilen Birincil Test": primary_test,
                "İstatistiksel Anlamlılık (p<0.05)": "Anlamlı Fark Var (p < 0.05)" if primary_p < 0.05 else "Anlamlı Fark Yok (p >= 0.05)",
            }
        )
    ht_cont_df = pd.DataFrame(rows)
    ht_cont_df.to_csv(os.path.join(OUTPUT_DIR, "adim2_hipotez_testleri_surekli.csv"), index=False, encoding="utf-8-sig")
    return ht_cont_df


def run_hypothesis_tests_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Kategorik değişkenler ile Kalp Hastalığı (target) arasındaki ilişkiyi
    Pearson Ki-Kare (Chi-Square) Bağımsızlık Testi, Cramér's V ve (2x2 tablolar için) Odds Ratio ile test eder.
    """
    rows = []
    for col in CATEGORICAL_VARS:
        sub = df[[col, "target"]].dropna()
        ct = pd.crosstab(sub[col], sub["target"])
        chi2, p_val, dof, expected = stats.chi2_contingency(ct)

        n = len(sub)
        min_dim = min(ct.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0.0

        # 2x2 tablolar için Odds Ratio ve Fisher Exact Test
        odds_ratio_str = "-"
        if ct.shape == (2, 2):
            table_arr = ct.to_numpy()
            # [[a, b], [c, d]] -> OR = (a*d)/(b*c)
            a, b = table_arr[0, 0], table_arr[0, 1]
            c, d = table_arr[1, 0], table_arr[1, 1]
            if b * c > 0:
                or_val = (a * d) / (b * c)
                _, fisher_p = stats.fisher_exact(table_arr)
                odds_ratio_str = f"OR = {or_val:.2f} (Fisher p={fisher_p:.4e})" if fisher_p < 0.001 else f"OR = {or_val:.2f} (Fisher p={fisher_p:.4f})"

        rows.append(
            {
                "Değişken": col,
                "Klinik Tanım": VARIABLE_LABELS[col],
                "Geçerli N": int(n),
                "Serbestlik Derecesi (sd)": int(dof),
                "Ki-Kare (χ²) İstatistiği": round(chi2, 4),
                "p-Değeri": f"{p_val:.4e}" if p_val < 0.0001 else f"{p_val:.4f}",
                "Cramér's V (Etki Büyüklüğü)": round(cramers_v, 4),
                "Odds Ratio (2x2)": odds_ratio_str,
                "İstatistiksel Anlamlılık (p<0.05)": "Anlamlı İlişki Var (p < 0.05)" if p_val < 0.05 else "Anlamlı İlişki Yok (p >= 0.05)",
            }
        )
    ht_cat_df = pd.DataFrame(rows)
    ht_cat_df.to_csv(os.path.join(OUTPUT_DIR, "adim2_hipotez_testleri_kategorik.csv"), index=False, encoding="utf-8-sig")
    return ht_cat_df


def generate_visualizations(df: pd.DataFrame) -> None:
    """Rapor ve sunum için yüksek çözünürlüklü (300 DPI) klinik görselleştirmeler üretir."""
    # 1. Hedef Sınıf Dağılımı Grafiği
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    counts = df["target"].value_counts().sort_index()
    labels = ["Sağlıklı (<%50 Darlık)\n[target = 0]", "Kalp Hastalığı (>%50 Darlık)\n[target = 1]"]
    colors = ["#2b8cbe", "#e34a33"]

    bars = axes[0].bar(labels, counts.values, color=colors, edgecolor="black", width=0.55)
    axes[0].set_title("Hedef Değişken Sınıf Frekansları (N = 303)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Hasta Sayısı (n)", fontsize=11)
    axes[0].set_ylim(0, 200)
    for bar, c in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            f"n = {c}\n(%{100*c/len(df):.1f})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    axes[1].pie(
        counts.values,
        labels=["Sağlıklı (0)", "Kalp Hastalığı (1)"],
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
        explode=(0.03, 0.03),
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    axes[1].set_title("Hedef Sınıf Oransal Dağılımı", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_hedef_sinif_dagilimi.png"), dpi=300)
    plt.close()

    # 2. Sürekli Değişkenlerin Histogram + KDE Dağılımları (Grup Kırılımlı)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    axes = axes.flatten()
    palette_map = {0: "#2b8cbe", 1: "#e34a33"}

    for idx, col in enumerate(CONTINUOUS_VARS):
        ax = axes[idx]
        sns.histplot(
            data=df,
            x=col,
            hue="target",
            kde=True,
            palette=palette_map,
            bins=20,
            alpha=0.45,
            ax=ax,
        )
        ax.set_title(f"{VARIABLE_LABELS[col]} Dağılımı", fontsize=11.5, fontweight="bold")
        ax.set_xlabel(VARIABLE_LABELS[col], fontsize=10)
        ax.set_ylabel("Frekans", fontsize=10)
        ax.legend(title="Tanı", labels=["Kalp Hastalığı (1)", "Sağlıklı (0)"])

    axes[5].axis("off")
    fig.suptitle(
        "Sürekli Klinik Değişkenlerin Sağlıklı ve Kalp Hastalığı Gruplarına Göre Dağılımı (Histogram & KDE)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIG_DIR, "fig2_surekli_degiskenler_histogram_kde.png"), dpi=300)
    plt.close()

    # 3. Sürekli Değişkenlerin Boxplot (Kutu Grafiği) ve Aykırı Değer Görselleştirmesi
    fig, axes = plt.subplots(1, 5, figsize=(18, 5.5))
    for idx, col in enumerate(CONTINUOUS_VARS):
        ax = axes[idx]
        sns.boxplot(
            data=df,
            x="target",
            y=col,
            hue="target",
            palette=palette_map,
            width=0.48,
            ax=ax,
            legend=False,
            flierprops={"marker": "o", "markersize": 5, "markerfacecolor": "#d95f02"},
        )
        ax.set_title(VARIABLE_LABELS[col], fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Sağlıklı (0)", "Hasta (1)"])
        ax.set_xlabel("")
        ax.set_ylabel(VARIABLE_LABELS[col], fontsize=10)

    fig.suptitle(
        "Sürekli Klinik Değişkenlerin Gruplara Göre Kutu Grafikleri (Boxplot) ve Aykırı Değerler",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_surekli_degiskenler_boxplot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Korelasyon Matrisi ve Isı Haritası (Spearman & Pearson)
    feature_cols = CONTINUOUS_VARS + CATEGORICAL_VARS + ["target"]
    corr_pearson = df[feature_cols].corr(method="pearson")
    corr_spearman = df[feature_cols].corr(method="spearman")

    corr_pearson.round(4).to_csv(os.path.join(OUTPUT_DIR, "adim2_korelasyon_matrisi_pearson.csv"), encoding="utf-8-sig")
    corr_spearman.round(4).to_csv(os.path.join(OUTPUT_DIR, "adim2_korelasyon_matrisi_spearman.csv"), encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.8))
    mask1 = np.triu(np.ones_like(corr_pearson, dtype=bool), k=1)
    sns.heatmap(
        corr_pearson,
        mask=mask1,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-0.7,
        vmax=0.7,
        linewidths=0.5,
        annot_kws={"size": 8},
        ax=axes[0],
    )
    axes[0].set_title("Pearson Doğrusal Korelasyon Isı Haritası", fontsize=12.5, fontweight="bold")

    mask2 = np.triu(np.ones_like(corr_spearman, dtype=bool), k=1)
    sns.heatmap(
        corr_spearman,
        mask=mask2,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-0.7,
        vmax=0.7,
        linewidths=0.5,
        annot_kws={"size": 8},
        ax=axes[1],
    )
    axes[1].set_title("Spearman Sıra Korelasyon Isı Haritası (Non-Parametrik)", fontsize=12.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_korelasyon_isi_haritasi.png"), dpi=300)
    plt.close()

    # 5. Kategorik Değişkenlere Göre Kalp Hastalığı Prevalansı Grafiği
    cat_plot_vars = ["sex", "cp", "exang", "slope", "ca", "thal"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    axes = axes.flatten()

    for idx, col in enumerate(cat_plot_vars):
        ax = axes[idx]
        ct_pct = pd.crosstab(df[col], df["target"], normalize="index") * 100
        ct_pct.plot(
            kind="bar",
            stacked=True,
            color=["#2b8cbe", "#e34a33"],
            edgecolor="black",
            ax=ax,
            width=0.65,
        )
        ax.set_title(f"{VARIABLE_LABELS[col]} — Hastalık Oranı (%)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Yüzde (%)", fontsize=10)
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylim(0, 112)
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Tanı", labels=["Sağlıklı (0)", "Hasta (1)"], loc="upper right", fontsize=8.5)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f%%", label_type="center", fontsize=8.5, color="white", fontweight="bold")

    fig.suptitle(
        "Kategorik Klinik Değişkenlerin Alt Gruplarına Göre Kalp Hastalığı Prevalansı (%)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIG_DIR, "fig5_kategorik_risk_dagilimi.png"), dpi=300)
    plt.close()


def preprocess_and_split_leakage_free(df: pd.DataFrame) -> dict:
    """
    Veri sızıntısını (data leakage) önlemek için:
    1. Önce %80 Eğitim / %20 Test olarak stratified biçimde böler.
    2. Eksik değer tamamlama (Imputation: sürekli/ordinal için medyan, nominal için en sık değer)
       parametrelerini YALNIZCA eğitim seti (X_train) üzerinde fit eder.
    3. Kategorik değişkenlere One-Hot Encoding uygular.
    4. Sürekli değişkenler için hem Z-Score (StandardScaler) hem de Min-Max (MinMaxScaler)
       ölçekleyicilerini YALNIZCA eğitim seti üzerinde fit ederek dönüştürür.
    """
    feature_cols = CONTINUOUS_VARS + CATEGORICAL_VARS
    X = df[feature_cols].copy()
    y = df["target"].copy()

    # 1. Stratified %80 Eğitim / %20 Test Bölünmesi
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 2. Eksik Değer Tamamlama (Imputation - Yalnızca X_train üzerinde fit edilir!)
    # Sürekli değişkenler + kesikli damar sayısı (ca) için Medyan, nominal değişkenler (thal vb.) için Mod
    num_ord_cols = CONTINUOUS_VARS + ["ca"]
    nom_cols = [c for c in CATEGORICAL_VARS if c != "ca"]

    imp_median = SimpleImputer(strategy="median")
    imp_mode = SimpleImputer(strategy="most_frequent")

    X_train_imp = X_train_raw.copy()
    X_test_imp = X_test_raw.copy()

    X_train_imp[num_ord_cols] = imp_median.fit_transform(X_train_raw[num_ord_cols])
    X_test_imp[num_ord_cols] = imp_median.transform(X_test_raw[num_ord_cols])

    X_train_imp[nom_cols] = imp_mode.fit_transform(X_train_raw[nom_cols])
    X_test_imp[nom_cols] = imp_mode.transform(X_test_raw[nom_cols])

    # Kategorik sütunları tam sayıya çevir
    for c in CATEGORICAL_VARS:
        X_train_imp[c] = X_train_imp[c].astype(int)
        X_test_imp[c] = X_test_imp[c].astype(int)

    # Ağaç tabanlı modellerin doğrudan da kullanabileceği Imputed (13 özellikli) eğitim/test setini kaydet
    X_train_imp.to_csv(os.path.join(PROCESSED_DIR, "X_train_imputed.csv"), index=False)
    X_test_imp.to_csv(os.path.join(PROCESSED_DIR, "X_test_imputed.csv"), index=False)

    # 3. Kategorik Değişkenlerin Dönüşümü (One-Hot Encoding)
    # Çok kategorili nominal/ordinal değişkenler: cp, restecg, slope, thal
    X_train_ohe = pd.get_dummies(X_train_imp, columns=NOMINAL_OHE_VARS, drop_first=False, dtype=int)
    X_test_ohe = pd.get_dummies(X_test_imp, columns=NOMINAL_OHE_VARS, drop_first=False, dtype=int)

    # Eğitim ve test sütun hizalaması (veri sızıntısı olmadan yalnızca eğitim sütun şeması baz alınır)
    X_test_ohe = X_test_ohe.reindex(columns=X_train_ohe.columns, fill_value=0)

    # 4. Sürekli Değişkenlerin Ölçeklenmesi (Z-Score StandardScaler & Min-Max Scaler)
    # 4a) Z-Score Ölçekleme
    z_scaler = StandardScaler()
    X_train_zscore = X_train_ohe.copy()
    X_test_zscore = X_test_ohe.copy()
    X_train_zscore[CONTINUOUS_VARS] = z_scaler.fit_transform(X_train_ohe[CONTINUOUS_VARS])
    X_test_zscore[CONTINUOUS_VARS] = z_scaler.transform(X_test_ohe[CONTINUOUS_VARS])

    # 4b) Min-Max Ölçekleme
    mm_scaler = MinMaxScaler()
    X_train_minmax = X_train_ohe.copy()
    X_test_minmax = X_test_ohe.copy()
    X_train_minmax[CONTINUOUS_VARS] = mm_scaler.fit_transform(X_train_ohe[CONTINUOUS_VARS])
    X_test_minmax[CONTINUOUS_VARS] = mm_scaler.transform(X_test_ohe[CONTINUOUS_VARS])

    # Tüm ön işlenmiş veri setlerini kaydet
    X_train_ohe.to_csv(os.path.join(PROCESSED_DIR, "X_train_ohe.csv"), index=False)
    X_test_ohe.to_csv(os.path.join(PROCESSED_DIR, "X_test_ohe.csv"), index=False)
    X_train_zscore.to_csv(os.path.join(PROCESSED_DIR, "X_train_zscore.csv"), index=False)
    X_test_zscore.to_csv(os.path.join(PROCESSED_DIR, "X_test_zscore.csv"), index=False)
    X_train_minmax.to_csv(os.path.join(PROCESSED_DIR, "X_train_minmax.csv"), index=False)
    X_test_minmax.to_csv(os.path.join(PROCESSED_DIR, "X_test_minmax.csv"), index=False)
    y_train.to_csv(os.path.join(PROCESSED_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(PROCESSED_DIR, "y_test.csv"), index=False)

    summary = {
        "n_total": int(len(df)),
        "n_train": int(len(X_train_raw)),
        "n_test": int(len(X_test_raw)),
        "train_disease_n": int((y_train == 1).sum()),
        "train_disease_pct": round(float((y_train == 1).mean() * 100), 2),
        "test_disease_n": int((y_test == 1).sum()),
        "test_disease_pct": round(float((y_test == 1).mean() * 100), 2),
        "train_missing_before": int(X_train_raw.isna().sum().sum()),
        "test_missing_before": int(X_test_raw.isna().sum().sum()),
        "train_missing_after": int(X_train_imp.isna().sum().sum()),
        "test_missing_after": int(X_test_imp.isna().sum().sum()),
        "ca_imputed_median_from_train": float(imp_median.statistics_[num_ord_cols.index("ca")]),
        "thal_imputed_mode_from_train": float(imp_mode.statistics_[nom_cols.index("thal")]),
        "n_features_raw": int(X_train_imp.shape[1]),
        "n_features_after_ohe": int(X_train_ohe.shape[1]),
        "ohe_columns": list(X_train_ohe.columns),
        "zscore_train_means": {
            c: round(float(m), 3) for c, m in zip(CONTINUOUS_VARS, z_scaler.mean_)
        },
        "zscore_train_stds": {
            c: round(float(s), 3) for c, s in zip(CONTINUOUS_VARS, z_scaler.scale_)
        },
    }

    with open(os.path.join(OUTPUT_DIR, "adim2_on_isleme_ozeti.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def main():
    print("=" * 85)
    print("BM492 - ADIM 2: VERİ ÖN İŞLEME VE BİYOİSTATİSTİKSEL ANALİZ (CRISP-DM 3-4)")
    print("=" * 85)

    df = pd.read_csv(CSV_DATA_PATH)

    # 1. Eksik Değer Analizi
    miss_df = analyze_missing_values(df)
    print("\n1. EKSİK DEĞER ANALİZİ:")
    print(miss_df[miss_df["Eksik Gözlem (n)"] > 0].to_string(index=False))

    # 2. Aykırı Değer Analizi
    out_df = detect_outliers(df)
    print("\n2. AYKIRI DEĞER (OUTLIER) ANALİZİ (IQR & Z-SKORU):")
    print(out_df.to_string(index=False))

    # 3. Hipotez Testleri - Sürekli Değişkenler
    ht_cont = run_hypothesis_tests_continuous(df)
    print("\n3. SÜREKLİ DEĞİŞKENLER İÇİN HİPOTEZ TESTLERİ (SAĞLIKLI vs KALP HASTALIĞI):")
    print(ht_cont.to_string(index=False))

    # 4. Hipotez Testleri - Kategorik Değişkenler
    ht_cat = run_hypothesis_tests_categorical(df)
    print("\n4. KATEGORİK DEĞİŞKENLER İÇİN HİPOTEZ TESTLERİ (PEARSON Kİ-KARE & CRAMÉR'S V):")
    print(ht_cat.to_string(index=False))

    # 5. Veri Görselleştirme
    generate_visualizations(df)
    print("\n5. VERİ GÖRSELLEŞTİRME (300 DPI GRAFİKLER 'outputs/figures/' KLASÖRÜNE KAYDEDİLDİ):")
    for fname in sorted(os.listdir(FIG_DIR)):
        print(f"   - {os.path.join(FIG_DIR, fname)}")

    # 6. Veri Sızıntısız Ön İşleme, One-Hot Encoding, Ölçekleme ve %80/%20 Bölünme
    prep_summary = preprocess_and_split_leakage_free(df)
    print("\n6. VERİ SIZINTISIZ (LEAKAGE-FREE) %80 EĞİTİM / %20 TEST BÖLÜNMESİ VE ÖN İŞLEME ÖZETİ:")
    print(json.dumps(prep_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

