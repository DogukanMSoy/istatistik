# -*- coding: utf-8 -*-
"""
BM492 Tıbbi İstatistik ve Tıp Bilişimine Giriş
Adım 3: Random Forest Modeli, Algoritma Eğitimi ve Baz Model Karşılaştırması (CRISP-DM 5)

Kapsam:
1. Karar Ağacı Matematiksel Temelleri: Eğitim verisi üzerinde Kök Düğüm Entropi H(S),
   Bilgi Kazancı (ID3), Kazanç Oranı (C4.5) ve Gini İndeksi Azalması (CART) hesabı.
2. Random Forest Hiperparametre Optimizasyonu (GridSearchCV - 5 Katlı Stratified CV):
   N_estimators, max_depth, min_samples_split, min_samples_leaf, max_features, criterion.
3. Baz Model Karşılaştırması:
   - Baz Model 1: Lojistik Regresyon (Logistic Regression)
   - Baz Model 2: Budanmamış Karar Ağacı (Unpruned Decision Tree - Overfitting gösterimi)
   - Baz Model 3: Budanmış Karar Ağacı (Pruned Decision Tree - CART Gini)
   - Baz Model 4: Budanmış Karar Ağacı (Pruned Decision Tree - ID3/C4.5 Entropi)
   - Ana Model  : Optimize Edilmiş Random Forest (Topluluk Öğrenmesi / Bagging)
4. Aşırı Öğrenme (Overfitting) Kontrolleri ve Çapraz Doğrulama (5-Fold ve 10-Fold Stratified CV,
   OOB Score, Öğrenme Eğrisi ve max_depth / N_estimators Doğrulama Eğrileri).
5. Değişken Önemi (Feature Importance): Gini (MDI) Önemi ve Permütasyon Önemi + Klinik Yorum.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_validate,
    learning_curve,
    validation_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

# Görsel stil ayarları
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", palette="muted")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

VARIABLE_LABELS = {
    "age": "Yaş (age)",
    "trestbps": "İstirahat KB (trestbps)",
    "chol": "Serum Kolesterol (chol)",
    "thalach": "Maks. Kalp Hızı (thalach)",
    "oldpeak": "ST Depresyonu (oldpeak)",
    "sex": "Cinsiyet (sex)",
    "cp": "Göğüs Ağrısı Tipi (cp)",
    "fbs": "Açlık Kan Şekeri (fbs)",
    "restecg": "İstirahat EKG (restecg)",
    "exang": "Egzersiz Anjinası (exang)",
    "slope": "ST Eğimi (slope)",
    "ca": "Floroskopi Damar Sayısı (ca)",
    "thal": "Talyum Sintigrafisi (thal)",
}


def entropy_binary(y: np.ndarray) -> float:
    """İkili hedef değişken için Shannon Entropisi H(S) = -sum(p_i * log2(p_i)) hesaplar."""
    if len(y) == 0:
        return 0.0
    p1 = np.mean(y == 1)
    p0 = 1.0 - p1
    h = 0.0
    if p0 > 0:
        h -= p0 * np.log2(p0)
    if p1 > 0:
        h -= p1 * np.log2(p1)
    return float(h)


def gini_binary(y: np.ndarray) -> float:
    """İkili hedef değişken için CART Gini Safsızlık İndeksi Gini(S) = 1 - sum(p_i^2) hesaplar."""
    if len(y) == 0:
        return 0.0
    p1 = np.mean(y == 1)
    p0 = 1.0 - p1
    return float(1.0 - (p0 ** 2 + p1 ** 2))


def compute_root_node_tree_mathematics(X_train: pd.DataFrame, y_train: np.ndarray) -> pd.DataFrame:
    """
    Eğitim verisi (n=242) üzerinde her bir klinik değişkenin tek başına kök düğümde (root node)
    sağladığı en iyi ikili bölünme üzerinden:
    - Kök Düğüm Entropisi H(S) ve Gini İndeksi Gini(S)
    - Bilgi Kazancı / Information Gain (ID3)
    - Bölünme Bilgisi / Split Info ve Kazanç Oranı / Gain Ratio (C4.5)
    - Gini Safsızlık Azalması / Delta Gini (CART)
    değerlerini hesaplar.
    """
    h_root = entropy_binary(y_train)
    g_root = gini_binary(y_train)
    n = len(y_train)

    rows = []
    for col in X_train.columns:
        vals = X_train[col].to_numpy()
        unique_vals = np.sort(np.unique(vals))
        best_ig = -1.0
        best_gain_ratio = -1.0
        best_dgini = -1.0
        best_thresh_str = ""

        # Olası eşik noktaları (sürekli veya kategorik ikili bölünme eşikleri)
        thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0 if len(unique_vals) > 1 else unique_vals
        for t in thresholds:
            left_mask = vals <= t
            right_mask = ~left_mask
            n_left = np.sum(left_mask)
            n_right = np.sum(right_mask)
            if n_left == 0 or n_right == 0:
                continue

            w_left = n_left / n
            w_right = n_right / n

            # Entropi ve Bilgi Kazancı (ID3)
            h_children = w_left * entropy_binary(y_train[left_mask]) + w_right * entropy_binary(y_train[right_mask])
            ig = h_root - h_children

            # C4.5 Split Info ve Gain Ratio
            split_info = -(w_left * np.log2(w_left) + w_right * np.log2(w_right))
            gain_ratio = ig / split_info if split_info > 0 else 0.0

            # CART Gini Azalması
            g_children = w_left * gini_binary(y_train[left_mask]) + w_right * gini_binary(y_train[right_mask])
            dgini = g_root - g_children

            if dgini > best_dgini:
                best_dgini = dgini
                best_ig = ig
                best_gain_ratio = gain_ratio
                best_thresh_str = f"<= {t:.2f}"

        rows.append(
            {
                "Değişken": col,
                "Klinik Tanım": VARIABLE_LABELS.get(col, col),
                "Kök Entropi H(S)": round(h_root, 4),
                "Kök Gini(S)": round(g_root, 4),
                "Optimal Bölünme Eşiği": best_thresh_str,
                "Bilgi Kazancı - IG (ID3)": round(best_ig, 4),
                "Kazanç Oranı - Gain Ratio (C4.5)": round(best_gain_ratio, 4),
                "Gini Azalması - ΔGini (CART)": round(best_dgini, 4),
            }
        )

    math_df = pd.DataFrame(rows).sort_values(by="Gini Azalması - ΔGini (CART)", ascending=False).reset_index(drop=True)
    math_df.to_csv(os.path.join(OUTPUT_DIR, "adim3_entropi_gini_kok_dugum_analizi.csv"), index=False, encoding="utf-8-sig")
    return math_df


def evaluate_model_metrics(model, X_tr, y_tr, X_te, y_te, cv5, cv10, model_name: str, feature_set_label: str) -> dict:
    """Bir modelin eğitim, 5-katlı CV, 10-katlı CV ve test seti performanslarını hesaplar."""
    y_tr_pred = model.predict(X_tr)
    y_tr_prob = model.predict_proba(X_tr)[:, 1]

    y_te_pred = model.predict(X_te)
    y_te_prob = model.predict_proba(X_te)[:, 1]

    tr_acc = accuracy_score(y_tr, y_tr_pred)
    tr_auc = roc_auc_score(y_tr, y_tr_prob)

    te_acc = accuracy_score(y_te, y_te_pred)
    te_auc = roc_auc_score(y_te, y_te_prob)
    te_f1 = f1_score(y_te, y_te_pred)
    te_prec = precision_score(y_te, y_te_pred)
    te_rec = recall_score(y_te, y_te_pred)
    tn, fp, fn, tp = confusion_matrix(y_te, y_te_pred).ravel()
    te_spec = tn / (tn + fp)

    scoring = {
        "acc": "accuracy",
        "auc": "roc_auc",
        "f1": "f1",
        "rec": "recall",
        "prec": "precision",
    }
    cv5_res = cross_validate(model, X_tr, y_tr, cv=cv5, scoring=scoring, n_jobs=1)
    cv10_res = cross_validate(model, X_tr, y_tr, cv=cv10, scoring={"acc": "accuracy", "auc": "roc_auc"}, n_jobs=1)

    oob_acc = getattr(model, "oob_score_", None)

    return {
        "Model": model_name,
        "Öznitelik Seti": feature_set_label,
        "Eğitim Doğruluğu (Train Acc)": round(float(tr_acc), 4),
        "Eğitim ROC-AUC": round(float(tr_auc), 4),
        "5-Katlı CV Doğruluk (Ort±SS)": f"{cv5_res['test_acc'].mean():.4f} ± {cv5_res['test_acc'].std():.4f}",
        "5-Katlı CV ROC-AUC (Ort±SS)": f"{cv5_res['test_auc'].mean():.4f} ± {cv5_res['test_auc'].std():.4f}",
        "10-Katlı CV Doğruluk (Ort±SS)": f"{cv10_res['test_acc'].mean():.4f} ± {cv10_res['test_acc'].std():.4f}",
        "10-Katlı CV ROC-AUC (Ort±SS)": f"{cv10_res['test_auc'].mean():.4f} ± {cv10_res['test_auc'].std():.4f}",
        "OOB Doğruluk (Bootstrapping)": round(float(oob_acc), 4) if oob_acc is not None else "-",
        "Test Doğruluğu (Test Acc)": round(float(te_acc), 4),
        "Test Duyarlılık (Sensitivity/Recall)": round(float(te_rec), 4),
        "Test Özgüllük (Specificity)": round(float(te_spec), 4),
        "Test Precision (Pozitif Belirleyicilik)": round(float(te_prec), 4),
        "Test F1-Skoru": round(float(te_f1), 4),
        "Test ROC-AUC": round(float(te_auc), 4),
        "Aşırı Öğrenme Farkı (Train - Test Acc)": round(float(tr_acc - te_acc), 4),
        "Aşırı Öğrenme Farkı (Train - CV5 Acc)": round(float(tr_acc - cv5_res["test_acc"].mean()), 4),
        "_cv5_acc_mean": round(float(cv5_res["test_acc"].mean()), 4),
        "_cv5_auc_mean": round(float(cv5_res["test_auc"].mean()), 4),
    }


def generate_step3_figures(
    X_train_imp: pd.DataFrame,
    y_train: np.ndarray,
    X_test_imp: pd.DataFrame,
    y_test: np.ndarray,
    rf_best: RandomForestClassifier,
    dt_gini_best: DecisionTreeClassifier,
    cv5: StratifiedKFold,
) -> pd.DataFrame:
    """
    1. fig6_asiri_ogrenme_ve_cv_analizi.png:
       - Sol panel: max_depth değişimine göre Karar Ağacı vs Random Forest doğrulama eğrisi (Overfitting kontrolü)
       - Sağ panel: Optimize edilmiş Random Forest Öğrenme Eğrisi (Learning Curve - örneklem büyüklüğüne göre)
    2. fig7_degisken_onemi_feature_importance.png:
       - Sol panel: Random Forest Gini (MDI) Değişken Önemi (%)
       - Sağ panel: Permütasyon Değişken Önemi (Test seti ROC-AUC etkisi)
    3. fig8_ornek_karar_agaci_yapisi.png:
       - Klinik karar kurallarını açıklamak için budanmış CART Karar Ağacı diyagramı
    """
    # --- ŞEKİL 6: Aşırı Öğrenme (Overfitting) ve Çapraz Doğrulama Eğrileri ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
    dt_train_scores, dt_val_scores = validation_curve(
        DecisionTreeClassifier(random_state=42),
        X_train_imp,
        y_train,
        param_name="max_depth",
        param_range=depths,
        cv=cv5,
        scoring="accuracy",
        n_jobs=1,
    )
    rf_train_scores, rf_val_scores = validation_curve(
        RandomForestClassifier(
            n_estimators=rf_best.n_estimators,
            min_samples_split=rf_best.min_samples_split,
            min_samples_leaf=rf_best.min_samples_leaf,
            max_features=rf_best.max_features,
            criterion=rf_best.criterion,
            random_state=42,
        ),
        X_train_imp,
        y_train,
        param_name="max_depth",
        param_range=depths,
        cv=cv5,
        scoring="accuracy",
        n_jobs=1,
    )

    axes[0].plot(depths, dt_train_scores.mean(axis=1), "o--", color="#d95f02", label="Tekil Karar Ağacı — Eğitim (Train)")
    axes[0].plot(depths, dt_val_scores.mean(axis=1), "s-", color="#d95f02", linewidth=2, label="Tekil Karar Ağacı — 5-Katlı CV")
    axes[0].plot(depths, rf_train_scores.mean(axis=1), "o--", color="#1b9e77", label="Random Forest — Eğitim (Train)")
    axes[0].plot(depths, rf_val_scores.mean(axis=1), "s-", color="#1b9e77", linewidth=2.5, label="Random Forest — 5-Katlı CV")
    axes[0].axvline(rf_best.max_depth if rf_best.max_depth is not None else 5, color="#1b9e77", linestyle=":", alpha=0.8, label=f"Seçilen RF max_depth = {rf_best.max_depth}")
    axes[0].set_title("Ağaç Derinliğine (max_depth) Göre Aşırı Öğrenme (Overfitting) Analizi", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Maksimum Ağaç Derinliği (max_depth)", fontsize=11)
    axes[0].set_ylabel("Doğruluk (Accuracy)", fontsize=11)
    axes[0].set_ylim(0.65, 1.03)
    axes[0].legend(loc="lower right", fontsize=9.5)

    # Sağ Panel: Öğrenme Eğrisi (Learning Curve)
    train_sizes, lc_train, lc_val = learning_curve(
        rf_best,
        X_train_imp,
        y_train,
        train_sizes=np.linspace(0.2, 1.0, 6),
        cv=cv5,
        scoring="roc_auc",
        n_jobs=1,
    )
    lc_train_mean = lc_train.mean(axis=1)
    lc_train_std = lc_train.std(axis=1)
    lc_val_mean = lc_val.mean(axis=1)
    lc_val_std = lc_val.std(axis=1)

    axes[1].plot(train_sizes, lc_train_mean, "o-", color="#2b8cbe", linewidth=2, label="Eğitim Seti ROC-AUC")
    axes[1].fill_between(train_sizes, lc_train_mean - lc_train_std, lc_train_mean + lc_train_std, alpha=0.15, color="#2b8cbe")
    axes[1].plot(train_sizes, lc_val_mean, "s-", color="#e34a33", linewidth=2.5, label="5-Katlı Çapraz Doğrulama (CV) ROC-AUC")
    axes[1].fill_between(train_sizes, lc_val_mean - lc_val_std, lc_val_mean + lc_val_std, alpha=0.18, color="#e34a33")
    axes[1].set_title("Random Forest Öğrenme Eğrisi (Learning Curve — ROC-AUC)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Eğitim Örneklem Büyüklüğü (n)", fontsize=11)
    axes[1].set_ylabel("ROC-AUC Skoru", fontsize=11)
    axes[1].set_ylim(0.75, 1.02)
    axes[1].legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_asiri_ogrenme_ve_cv_analizi.png"), dpi=300)
    plt.close()

    # --- ŞEKİL 7: Değişken Önemi (Feature Importance: MDI vs Permütasyon) ---
    mdi_imp = rf_best.feature_importances_ * 100.0
    perm_res = permutation_importance(
        rf_best, X_test_imp, y_test, scoring="roc_auc", n_repeats=30, random_state=42, n_jobs=1
    )

    fi_df = pd.DataFrame(
        {
            "Değişken": X_train_imp.columns,
            "Klinik Tanım": [VARIABLE_LABELS.get(c, c) for c in X_train_imp.columns],
            "Gini / MDI Önemi (%)": np.round(mdi_imp, 2),
            "Permütasyon Önemi (Ort. ΔAUC)": np.round(perm_res.importances_mean, 4),
            "Permütasyon Önemi SS": np.round(perm_res.importances_std, 4),
        }
    ).sort_values(by="Gini / MDI Önemi (%)", ascending=False).reset_index(drop=True)

    fi_df["Önem Sırası (Rank)"] = np.arange(1, len(fi_df) + 1)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "adim3_degisken_onemi.csv"), index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    fi_sorted_mdi = fi_df.sort_values(by="Gini / MDI Önemi (%)", ascending=True)
    bars1 = axes[0].barh(
        fi_sorted_mdi["Klinik Tanım"],
        fi_sorted_mdi["Gini / MDI Önemi (%)"],
        color="#2b8cbe",
        edgecolor="black",
        height=0.68,
    )
    axes[0].set_title("Random Forest Değişken Önemi — Gini / Safsızlık Azalması (%)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Göreli Önem Payı (%)", fontsize=11)
    axes[0].set_xlim(0, max(fi_sorted_mdi["Gini / MDI Önemi (%)"]) * 1.18)
    for bar in bars1:
        w = bar.get_width()
        axes[0].text(w + 0.3, bar.get_y() + bar.get_height() / 2, f"%{w:.1f}", va="center", fontsize=9.5, fontweight="bold")

    fi_sorted_perm = fi_df.sort_values(by="Permütasyon Önemi (Ort. ΔAUC)", ascending=True)
    bars2 = axes[1].barh(
        fi_sorted_perm["Klinik Tanım"],
        fi_sorted_perm["Permütasyon Önemi (Ort. ΔAUC)"],
        xerr=fi_sorted_perm["Permütasyon Önemi SS"],
        color="#e34a33",
        edgecolor="black",
        height=0.68,
        capsize=3,
    )
    axes[1].set_title("Permütasyon Değişken Önemi (Test Seti ROC-AUC Katkısı)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Ortalama ROC-AUC Düşüşü (ΔAUC)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig7_degisken_onemi_feature_importance.png"), dpi=300)
    plt.close()

    # --- ŞEKİL 8: Yorumlanabilir Karar Ağacı Yapısı Görselleştirmesi (CART) ---
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        dt_gini_best,
        feature_names=[VARIABLE_LABELS.get(c, c) for c in X_train_imp.columns],
        class_names=["Sağlıklı (0)", "Kalp Hastalığı (1)"],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        max_depth=3,
        fontsize=10,
        ax=ax,
    )
    ax.set_title(
        "Klinik Karar Ağacı (CART - Gini İndeksi) İlk 3 Düzey Bölünme Kuralları",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig8_ornek_karar_agaci_yapisi.png"), dpi=300)
    plt.close()

    return fi_df


def main():
    print("=" * 88)
    print("BM492 - ADIM 3: RANDOM FOREST MODELİ, ALGORİTMA EĞİTİMİ VE BAZ MODEL KARŞILAŞTIRMASI")
    print("=" * 88)

    # 1. Ön İşlenmiş Eğitim ve Test Veri Setlerini Yükle
    X_train_imp = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train_imputed.csv"))
    X_test_imp = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test_imputed.csv"))
    X_train_zscore = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train_zscore.csv"))
    X_test_zscore = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test_zscore.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv"))["target"].to_numpy()
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv"))["target"].to_numpy()

    # 2. Kök Düğüm Entropi (ID3/C4.5) ve Gini İndeksi (CART) Matematiksel Analizi
    math_df = compute_root_node_tree_mathematics(X_train_imp, y_train)
    print("\n1. KARAR AĞACI TEMELLERİ: KÖK DÜĞÜM ENTROPİ, BİLGİ KAZANCI (ID3/C4.5) VE GİNİ (CART) ANALİZİ:")
    print(math_df.to_string(index=False))

    # 3. Çapraz Doğrulama Yapılandırması (5-Katlı ve 10-Katlı Stratified K-Fold)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    # 4. BAZ MODEL 1: Lojistik Regresyon (Z-Score Ölçeklenmiş + OHE Verisi Üzerinde GridSearchCV)
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=42),
        param_grid={"C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]},
        cv=cv5,
        scoring="roc_auc",
        n_jobs=1,
    )
    lr_grid.fit(X_train_zscore, y_train)
    lr_best = lr_grid.best_estimator_

    # Ayrıca CDSS prototipinde doğrudan 13 klinik özellikle de kıyaslanabilmesi için 13-özellikli Lojistik Regresyon
    lr_imp_grid = GridSearchCV(
        LogisticRegression(max_iter=2000, random_state=42),
        param_grid={"C": [0.01, 0.1, 0.5, 1.0, 5.0]},
        cv=cv5,
        scoring="roc_auc",
        n_jobs=1,
    )
    lr_imp_grid.fit(X_train_imp, y_train)
    lr_imp_best = lr_imp_grid.fit(X_train_imp, y_train).best_estimator_

    # 5. BAZ MODEL 2a: Budanmamış Karar Ağacı (Unpruned Decision Tree - Overfitting Gösterimi)
    dt_unpruned = DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=42)
    dt_unpruned.fit(X_train_imp, y_train)

    # 6. BAZ MODEL 2b: Budanmış Karar Ağacı (CART - Gini İndeksi, GridSearchCV)
    dt_gini_grid = GridSearchCV(
        DecisionTreeClassifier(criterion="gini", random_state=42),
        param_grid={
            "max_depth": [2, 3, 4, 5, 6],
            "min_samples_split": [2, 5, 10, 15],
            "min_samples_leaf": [2, 4, 6, 8, 10],
        },
        cv=cv5,
        scoring="roc_auc",
        n_jobs=1,
    )
    dt_gini_grid.fit(X_train_imp, y_train)
    dt_gini_best = dt_gini_grid.best_estimator_

    # 7. BAZ MODEL 2c: Budanmış Karar Ağacı (ID3/C4.5 Yaklaşımı - Entropi / Bilgi Kazancı, GridSearchCV)
    dt_ent_grid = GridSearchCV(
        DecisionTreeClassifier(criterion="entropy", random_state=42),
        param_grid={
            "max_depth": [2, 3, 4, 5, 6],
            "min_samples_split": [2, 5, 10, 15],
            "min_samples_leaf": [2, 4, 6, 8, 10],
        },
        cv=cv5,
        scoring="roc_auc",
        n_jobs=1,
    )
    dt_ent_grid.fit(X_train_imp, y_train)
    dt_ent_best = dt_ent_grid.best_estimator_

    # 8. ANA MODEL: Random Forest (Rastgele Orman - GridSearchCV Hiperparametre Optimizasyonu)
    rf_param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [4, 5, 6],
        "min_samples_split": [5, 10],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt"],
        "criterion": ["gini", "entropy"],
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(bootstrap=True, oob_score=True, random_state=42, n_jobs=1),
        param_grid=rf_param_grid,
        cv=cv5,
        scoring="roc_auc",
        n_jobs=1,
    )
    rf_grid.fit(X_train_imp, y_train)
    rf_best = rf_grid.best_estimator_

    # Ayrıca 22-özellikli OHE veri seti üzerinde de Random Forest kontrolü
    rf_ohe_grid = GridSearchCV(
        RandomForestClassifier(bootstrap=True, oob_score=True, random_state=42, n_jobs=1),
        param_grid={
            "n_estimators": [100, 200, 300],
            "max_depth": [4, 5, 6, 8],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [2, 4],
            "max_features": ["sqrt"],
            "criterion": ["gini", "entropy"],
        },
        cv=cv5,
        scoring="roc_auc",
        n_jobs=1,
    )
    rf_ohe_grid.fit(X_train_zscore, y_train)
    rf_ohe_best = rf_ohe_grid.best_estimator_

    print("\n2. HİPERPARAMETRE OPTİMİZASYONU (GridSearchCV - 5-Katlı Stratified CV) EN İYİ PARAMETRELER:")
    print(f"   - Lojistik Regresyon (OHE+ZScore) : {lr_grid.best_params_} (CV5 AUC = {lr_grid.best_score_:.4f})")
    print(f"   - Karar Ağacı (CART - Gini)       : {dt_gini_grid.best_params_} (CV5 AUC = {dt_gini_grid.best_score_:.4f})")
    print(f"   - Karar Ağacı (ID3/C4.5 - Entropi): {dt_ent_grid.best_params_} (CV5 AUC = {dt_ent_grid.best_score_:.4f})")
    print(f"   - Random Forest (13 Klinik Öznit.): {rf_grid.best_params_} (CV5 AUC = {rf_grid.best_score_:.4f}, OOB Acc = {rf_best.oob_score_:.4f})")
    print(f"   - Random Forest (22 OHE Öznitelik): {rf_ohe_grid.best_params_} (CV5 AUC = {rf_ohe_grid.best_score_:.4f}, OOB Acc = {rf_ohe_best.oob_score_:.4f})")

    # 9. Tüm Modellerin Karşılaştırma ve Aşırı Öğrenme (Overfitting) Tablosu
    comparison_rows = [
        evaluate_model_metrics(
            dt_unpruned, X_train_imp, y_train, X_test_imp, y_test, cv5, cv10,
            "Karar Ağacı (Budanmamış / Unpruned CART)", "13 Klinik Değişken"
        ),
        evaluate_model_metrics(
            dt_gini_best, X_train_imp, y_train, X_test_imp, y_test, cv5, cv10,
            "Karar Ağacı (Budanmış CART - Gini)", "13 Klinik Değişken"
        ),
        evaluate_model_metrics(
            dt_ent_best, X_train_imp, y_train, X_test_imp, y_test, cv5, cv10,
            "Karar Ağacı (Budanmış ID3/C4.5 - Entropi)", "13 Klinik Değişken"
        ),
        evaluate_model_metrics(
            lr_best, X_train_zscore, y_train, X_test_zscore, y_test, cv5, cv10,
            "Lojistik Regresyon (Baz Model - L2)", "22 OHE + Z-Score Değişken"
        ),
        evaluate_model_metrics(
            rf_ohe_best, X_train_zscore, y_train, X_test_zscore, y_test, cv5, cv10,
            "Random Forest (OHE 22 Öznitelik)", "22 OHE + Z-Score Değişken"
        ),
        evaluate_model_metrics(
            rf_best, X_train_imp, y_train, X_test_imp, y_test, cv5, cv10,
            "Random Forest (Ana Model - Optimize)", "13 Klinik Değişken"
        ),
    ]

    comp_df = pd.DataFrame(comparison_rows)
    comp_df_clean = comp_df.drop(columns=["_cv5_acc_mean", "_cv5_auc_mean"])
    comp_df_clean.to_csv(os.path.join(OUTPUT_DIR, "adim3_model_karsilastirma_ve_cv.csv"), index=False, encoding="utf-8-sig")

    print("\n3. MODEL KARŞILAŞTIRMA, ÇAPRAZ DOĞRULAMA VE AŞIRI ÖĞRENME (OVERFITTING) TABLOSU:")
    print(comp_df_clean.to_string(index=False))

    # 10. Görselleştirmeler ve Değişken Önemi (Feature Importance)
    fi_df = generate_step3_figures(X_train_imp, y_train, X_test_imp, y_test, rf_best, dt_gini_best, cv5)
    print("\n4. RANDOM FOREST DEĞİŞKEN ÖNEMİ (FEATURE IMPORTANCE — GINI MDI & PERMÜTASYON):")
    print(fi_df.to_string(index=False))

    # 11. Eğitilmiş Modelleri ve Hiperparametre Özetini Kaydet (Adım 4 ve Adım 5 CDSS için)
    joblib.dump(rf_best, os.path.join(MODEL_DIR, "random_forest_best.pkl"))
    joblib.dump(rf_ohe_best, os.path.join(MODEL_DIR, "random_forest_ohe_best.pkl"))
    joblib.dump(lr_best, os.path.join(MODEL_DIR, "logistic_regression_best.pkl"))
    joblib.dump(lr_imp_best, os.path.join(MODEL_DIR, "logistic_regression_13feat.pkl"))
    joblib.dump(dt_gini_best, os.path.join(MODEL_DIR, "decision_tree_gini_best.pkl"))
    joblib.dump(dt_ent_best, os.path.join(MODEL_DIR, "decision_tree_entropy_best.pkl"))
    joblib.dump(dt_unpruned, os.path.join(MODEL_DIR, "decision_tree_unpruned.pkl"))

    summary_json = {
        "rf_best_params": rf_grid.best_params_,
        "rf_cv5_best_auc": round(float(rf_grid.best_score_), 4),
        "rf_oob_score": round(float(rf_best.oob_score_), 4),
        "rf_ohe_best_params": rf_ohe_grid.best_params_,
        "rf_ohe_cv5_best_auc": round(float(rf_ohe_grid.best_score_), 4),
        "dt_gini_best_params": dt_gini_grid.best_params_,
        "dt_entropy_best_params": dt_ent_grid.best_params_,
        "lr_best_params": lr_grid.best_params_,
        "top5_features_mdi": fi_df.head(5)[["Değişken", "Klinik Tanım", "Gini / MDI Önemi (%)"]].to_dict(orient="records"),
    }
    with open(os.path.join(OUTPUT_DIR, "adim3_model_ozeti.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    print("\n5. ÜRETİLEN GRAFİKLER VE KAYDEDİLEN MODELLER:")
    print(f"   - {os.path.join(FIG_DIR, 'fig6_asiri_ogrenme_ve_cv_analizi.png')}")
    print(f"   - {os.path.join(FIG_DIR, 'fig7_degisken_onemi_feature_importance.png')}")
    print(f"   - {os.path.join(FIG_DIR, 'fig8_ornek_karar_agaci_yapisi.png')}")
    print(f"   - Modeller '{MODEL_DIR}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
