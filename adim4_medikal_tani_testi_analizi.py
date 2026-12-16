# -*- coding: utf-8 -*-
"""
BM492 Tıbbi İstatistik ve Tıp Bilişimine Giriş
Adım 4: Medikal Tanı Testi Performans Analizi (CRISP-DM 6)

Kapsam:
1. Altın Standart (Koroner Anjiyografi) karşısında Karışıklık Matrisi (GP, YP, GN, YN)
2. Medikal İstatistik ve Tanı Testi Performans Ölçütleri:
   - Duyarlılık / Sensitivity (Recall) = GP / (GP + YN)
   - Özgüllük / Specificity = GN / (YP + GN)
   - Pozitif Belirleyicilik / Precision P(PB) (PPV) = GP / (GP + YP)
   - Negatif Belirleyicilik / P(NB) (NPV) = GN / (GN + YN)
   - Doğruluk / Accuracy = (GP + GN) / N
   - F1-Skoru = 2 * (Precision * Recall) / (Precision + Recall)
   - Youden İndeksi (J) = Duyarlılık + Özgüllük - 1
   - Olabilirlik Oranları (LR+, LR-) ve Tanısal Odds Oranı (DOR)
3. ROC Eğrisi, AUC (%95 Bootstrap Güven Aralığı ile) ve Precision-Recall Eğrisi
4. Optimal Kesim Noktası (Cut-off) Analizi (Youden İndeksi, ROC (0,1) Öklid Uzaklığı ve
   Klinik Tarama [Yanlış Negatif Maliyeti Odaklı] Eşiği)
5. Ana Model (Random Forest) ve Baz Modellerin (Lojistik Regresyon, CART Gini, ID3/C4.5 Entropi,
   Budanmamış Ağaç) Tablo ve Grafik Halinde Karşılaştırılması.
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
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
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


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple:
    """Binom oranları (Duyarlılık, Özgüllük, Doğruluk vb.) için %95 Wilson Güven Aralığı hesaplar."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + (z ** 2) / n
    center = (p + (z ** 2) / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) / n) + (z ** 2) / (4 * (n ** 2)))) / denom
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple:
    """ROC-AUC için %95 Bootstrap Güven Aralığı hesaplar."""
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))


def compute_diagnostic_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, model_label: str, y_pred_override: np.ndarray = None) -> dict:
    """Verilen olasılık kesim noktasında (cut-off) tüm medikal tanı testi metriklerini hesaplar."""
    if y_pred_override is not None:
        y_pred = y_pred_override
    else:
        y_pred = (y_prob >= threshold).astype(int)
    gn, yp, yn, gp = confusion_matrix(y_true, y_pred).ravel()
    n_total = len(y_true)
    n_pos = gp + yn  # Altın standart Hasta sayısı (n=28)
    n_neg = gn + yp  # Altın standart Sağlıklı sayısı (n=33)

    # Temel tanı testi metrikleri
    sens = gp / n_pos if n_pos > 0 else 0.0           # Duyarlılık (Sensitivity / Recall)
    spec = gn / n_neg if n_neg > 0 else 0.0           # Özgüllük (Specificity)
    ppv = gp / (gp + yp) if (gp + yp) > 0 else 0.0    # Pozitif Belirleyicilik P(PB) / Precision
    npv = gn / (gn + yn) if (gn + yn) > 0 else 0.0    # Negatif Belirleyicilik P(NB) / NPV
    acc = (gp + gn) / n_total                         # Doğruluk (Accuracy)
    f1 = (2 * ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0.0  # F1-Score
    youden_j = sens + spec - 1.0                      # Youden İndeksi (J)
    roc_dist = float(np.sqrt((1.0 - sens) ** 2 + (1.0 - spec) ** 2))  # ROC (0,1) ideal noktasına Öklid uzaklığı

    # Olabilirlik oranları (Likelihood Ratios) ve Tanısal Odds Oranı (DOR)
    lr_pos = sens / (1.0 - spec) if (1.0 - spec) > 1e-9 else np.inf
    lr_neg = (1.0 - sens) / spec if spec > 1e-9 else np.inf
    dor = (lr_pos / lr_neg) if (lr_neg > 1e-9 and np.isfinite(lr_pos)) else np.inf

    # ROC-AUC ve PR-AUC (Eşikten bağımsız olasılık sıralama performansı)
    auc_val = roc_auc_score(y_true, y_prob)
    auc_low, auc_high = bootstrap_auc_ci(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    sens_ci = wilson_ci(int(gp), int(n_pos))
    spec_ci = wilson_ci(int(gn), int(n_neg))
    acc_ci = wilson_ci(int(gp + gn), int(n_total))

    return {
        "Model / Strateji": model_label,
        "Kesim Noktası (Cut-off)": round(float(threshold), 3),
        "GP (Gerçek Pozitif / TP)": int(gp),
        "YP (Yanlış Pozitif / FP)": int(yp),
        "GN (Gerçek Negatif / TN)": int(gn),
        "YN (Yanlış Negatif / FN)": int(yn),
        "Duyarlılık / Recall (%)": round(sens * 100, 2),
        "Duyarlılık %95 GA": f"%{sens_ci[0]*100:.1f} - %{sens_ci[1]*100:.1f}",
        "Özgüllük / Specificity (%)": round(spec * 100, 2),
        "Özgüllük %95 GA": f"%{spec_ci[0]*100:.1f} - %{spec_ci[1]*100:.1f}",
        "Pozitif Belirleyicilik P(PB) / Precision (%)": round(ppv * 100, 2),
        "Negatif Belirleyicilik P(NB) / NPV (%)": round(npv * 100, 2),
        "Doğruluk / Accuracy (%)": round(acc * 100, 2),
        "Doğruluk %95 GA": f"%{acc_ci[0]*100:.1f} - %{acc_ci[1]*100:.1f}",
        "F1-Skoru (%)": round(f1 * 100, 2),
        "Youden İndeksi (J)": round(float(youden_j), 4),
        "ROC (0,1) Uzaklığı (d)": round(roc_dist, 4),
        "LR+ (Pozitif Olabilirlik)": round(float(lr_pos), 2) if np.isfinite(lr_pos) else "Inf",
        "LR- (Negatif Olabilirlik)": round(float(lr_neg), 3) if np.isfinite(lr_neg) else "Inf",
        "DOR (Tanısal Odds Oranı)": round(float(dor), 2) if np.isfinite(dor) else "Inf",
        "ROC-AUC": round(float(auc_val), 4),
        "ROC-AUC %95 GA": f"{auc_low:.4f} - {auc_high:.4f}",
        "PR-AUC": round(float(pr_auc), 4),
    }


def analyze_cutoff_spectrum(y_true: np.ndarray, y_prob: np.ndarray) -> tuple:
    """
    Random Forest olasılık tahminleri için farklı kesim noktalarını (cut-off) tarar,
    1) Maksimum Youden İndeksi (J_max) veren istatistiksel optimal kesim noktasını (c*)
    2) Yanlış Negatifi (YN) minimize eden yüksek duyarlılıklı (>= %96) klinik tarama kesim noktasını (c_klinik)
    belirler.
    """
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    spec_arr = 1.0 - fpr
    youden_arr = tpr + spec_arr - 1.0
    dist_arr = np.sqrt((1.0 - tpr) ** 2 + fpr ** 2)

    # 1. İstatistiksel Optimal Kesim Noktası (Maksimum Youden İndeksi)
    best_youden_idx = int(np.argmax(youden_arr))
    c_youden = float(np.floor(roc_thresholds[best_youden_idx] * 10000.0) / 10000.0)

    # 2. Klinik Tarama / Rule-Out Kesim Noktası (Duyarlılık = %100.0 [YN = 0] koşulunda en yüksek özgüllüğü veren eşik)
    zero_fn_indices = np.where(tpr >= 1.0 - 1e-9)[0]
    best_clin_idx = int(zero_fn_indices[np.argmax(youden_arr[zero_fn_indices])])
    c_clinical = float(np.floor(roc_thresholds[best_clin_idx] * 10000.0) / 10000.0)

    # Düzenli kesim noktası tablosu (0.15'ten 0.80'e + özel noktalar)
    grid_thresholds = sorted(list(set([0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, round(c_youden, 4), round(c_clinical, 4)])))
    rows = []
    for c in grid_thresholds:
        m = compute_diagnostic_metrics(y_true, y_prob, c, "Random Forest")
        tag = "Standart Eşik (0.50)" if abs(c - 0.50) < 1e-4 else (
            "Youden Optimal Eşik (J_max)" if abs(c - round(c_youden, 4)) < 1e-4 else (
                "Klinik Tarama Eşiği (Düşük YN)" if abs(c - round(c_clinical, 4)) < 1e-4 else "-"
            )
        )
        rows.append(
            {
                "Kesim Noktası (Cut-off)": round(c, 4),
                "Klinik / İstatistiksel Rol": tag,
                "GP (TP)": m["GP (Gerçek Pozitif / TP)"],
                "YP (FP)": m["YP (Yanlış Pozitif / FP)"],
                "GN (TN)": m["GN (Gerçek Negatif / TN)"],
                "YN (FN)": m["YN (Yanlış Negatif / FN)"],
                "Duyarlılık / Sensitivity (%)": m["Duyarlılık / Recall (%)"],
                "Özgüllük / Specificity (%)": m["Özgüllük / Specificity (%)"],
                "Pozitif Belirleyicilik P(PB) (%)": m["Pozitif Belirleyicilik P(PB) / Precision (%)"],
                "Negatif Belirleyicilik P(NB) (%)": m["Negatif Belirleyicilik P(NB) / NPV (%)"],
                "Doğruluk / Accuracy (%)": m["Doğruluk / Accuracy (%)"],
                "F1-Skoru (%)": m["F1-Skoru (%)"],
                "Youden İndeksi (J)": m["Youden İndeksi (J)"],
                "ROC (0,1) Uzaklığı (d)": m["ROC (0,1) Uzaklığı (d)"],
            }
        )

    cutoff_df = pd.DataFrame(rows)
    cutoff_df.to_csv(os.path.join(OUTPUT_DIR, "adim4_cutoff_esik_analizi.csv"), index=False, encoding="utf-8-sig")
    return cutoff_df, c_youden, c_clinical


def generate_step4_figures(
    y_test: np.ndarray,
    prob_dict: dict,
    c_youden: float,
    c_clinical: float,
) -> None:
    """
    1. fig9_karisiklik_matrisleri_karsilastirma.png:
       GP, YP, GN, YN etiketli 4'lü Karışıklık Matrisi karşılaştırması.
    2. fig10_roc_egrisi_ve_auc_karsilastirma.png:
       Tüm modellerin ROC Eğrileri + Optimal Kesim Noktaları + Precision-Recall Eğrileri.
    3. fig11_optimal_kesim_noktasi_cutoff_analizi.png:
       Kesim noktasına (c) göre Duyarlılık, Özgüllük, P(PB), P(NB), F1, Youden J ve YN/YP hata sayıları.
    """
    rf_prob = prob_dict["Random Forest (Ana Model)"]

    # --- ŞEKİL 9: 4'lü Karışıklık Matrisi (Confusion Matrix) ---
    cm_configs = [
        ("Random Forest — Standart Eşik (c = 0.50)", rf_prob, 0.50, "Blues"),
        (f"Random Forest — Youden Optimal (c* = {c_youden:.3f})", rf_prob, c_youden, "Greens"),
        (f"Random Forest — Klinik Tarama (c = {c_clinical:.3f})", rf_prob, c_clinical, "Purples"),
        ("Lojistik Regresyon — Baz Model (c = 0.50)", prob_dict["Lojistik Regresyon (Baz Model)"], 0.50, "Oranges"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.5))
    axes = axes.flatten()

    for idx, (title, probs, thresh, cmap_name) in enumerate(cm_configs):
        ax = axes[idx]
        preds = (probs >= thresh).astype(int)
        gn, yp, yn, gp = confusion_matrix(y_test, preds).ravel()
        cm_mat = np.array([[gn, yp], [yn, gp]])
        n_tot = len(y_test)

        annot_labels = np.array(
            [
                [
                    f"GN (True Negative)\n{gn} olgu\n(Toplamın %{100*gn/n_tot:.1f}'i)\n[Özgüllük: %{100*gn/(gn+yp):.1f}]",
                    f"YP (False Positive)\n{yp} olgu\n(Toplamın %{100*yp/n_tot:.1f}'i)\n[Tip I Hata / α]",
                ],
                [
                    f"YN (False Negative)\n{yn} olgu\n(Toplamın %{100*yn/n_tot:.1f}'i)\n[Tip II Hata / β - Kritik!]",
                    f"GP (True Positive)\n{gp} olgu\n(Toplamın %{100*gp/n_tot:.1f}'i)\n[Duyarlılık: %{100*gp/(gp+yn):.1f}]",
                ],
            ]
        )

        sns.heatmap(
            cm_mat,
            annot=annot_labels,
            fmt="",
            cmap=cmap_name,
            cbar=False,
            linewidths=2,
            linecolor="black",
            annot_kws={"size": 10, "fontweight": "bold"},
            ax=ax,
        )
        acc = (gp + gn) / n_tot * 100
        f1 = (2 * gp) / (2 * gp + yp + yn) * 100
        ax.set_title(f"{title}\nDoğruluk: %{acc:.2f} | F1: %{f1:.2f} | YN: {yn} Hasta", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Model Tahmini ( Karar Destek Çıktısı )", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Altın Standart ( Koroner Anjiyografi )", fontsize=10.5, fontweight="bold")
        ax.set_xticklabels(["Sağlıklı (0)", "Kalp Hastalığı (1)"], fontsize=10.5)
        ax.set_yticklabels(["Sağlıklı (0)", "Kalp Hastalığı (1)"], fontsize=10.5, rotation=0)

    fig.suptitle(
        "Altın Standart (Koroner Anjiyografi) Karşısında Karışıklık Matrisleri (Test Seti, n = 61)",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIG_DIR, "fig9_karisiklik_matrisleri_karsilastirma.png"), dpi=300)
    plt.close()

    # --- ŞEKİL 10: Karşılaştırmalı ROC Eğrisi (AUC) ve Precision-Recall Eğrisi ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    colors = {
        "Random Forest (Ana Model)": "#1b9e77",
        "Lojistik Regresyon (Baz Model)": "#2b8cbe",
        "Karar Ağacı (Budanmış ID3/C4.5 - Entropi)": "#7570b3",
        "Karar Ağacı (Budanmış CART - Gini)": "#d95f02",
        "Karar Ağacı (Budanmamış CART)": "#e7298a",
    }
    linestyles = {
        "Random Forest (Ana Model)": "-",
        "Lojistik Regresyon (Baz Model)": "--",
        "Karar Ağacı (Budanmış ID3/C4.5 - Entropi)": "-.",
        "Karar Ağacı (Budanmış CART - Gini)": ":",
        "Karar Ağacı (Budanmamış CART)": ":",
    }

    for name, probs in prob_dict.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        lw = 2.8 if "Random Forest" in name else 1.9
        axes[0].plot(
            fpr,
            tpr,
            color=colors.get(name, "black"),
            linestyle=linestyles.get(name, "-"),
            linewidth=lw,
            label=f"{name} (AUC = {auc_val:.4f})",
        )

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        axes[1].plot(
            rec,
            prec,
            color=colors.get(name, "black"),
            linestyle=linestyles.get(name, "-"),
            linewidth=lw,
            label=f"{name} (PR-AUC = {ap_val:.4f})",
        )

    # Random Forest üzerinde kesim noktalarını ROC eğrisinde işaretle
    m_std = compute_diagnostic_metrics(y_test, rf_prob, 0.50, "RF 0.50")
    m_you = compute_diagnostic_metrics(y_test, rf_prob, c_youden, "RF Youden")
    m_cli = compute_diagnostic_metrics(y_test, rf_prob, c_clinical, "RF Klinik")

    axes[0].scatter(
        1 - m_you["Özgüllük / Specificity (%)"] / 100.0,
        m_you["Duyarlılık / Recall (%)"] / 100.0,
        color="#e34a33",
        s=110,
        zorder=6,
        edgecolor="black",
        label=f"Youden Optimal c*={c_youden:.3f} (Duy=%{m_you['Duyarlılık / Recall (%)']:.1f}, Özg=%{m_you['Özgüllük / Specificity (%)']:.1f})",
    )
    axes[0].scatter(
        1 - m_cli["Özgüllük / Specificity (%)"] / 100.0,
        m_cli["Duyarlılık / Recall (%)"] / 100.0,
        color="#feb24c",
        s=110,
        marker="D",
        zorder=6,
        edgecolor="black",
        label=f"Klinik Tarama c={c_clinical:.3f} (Duy=%{m_cli['Duyarlılık / Recall (%)']:.1f}, Özg=%{m_cli['Özgüllük / Specificity (%)']:.1f})",
    )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Rastgele Tahmin (AUC = 0.5000)")
    axes[0].set_title("Alıcı İşletim Karakteristiği (ROC) Eğrisi ve Kesim Noktaları", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("1 - Özgüllük (Yanlış Pozitif Oranı / FPR)", fontsize=11)
    axes[0].set_ylabel("Duyarlılık / Sensitivity (Gerçek Pozitif Oranı / TPR)", fontsize=11)
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.04)
    axes[0].legend(loc="lower right", fontsize=8.8)

    baseline_prevalence = np.mean(y_test == 1)
    axes[1].axhline(baseline_prevalence, color="gray", linestyle="--", alpha=0.6, label=f"Prevalans Baz Çizgisi (%{baseline_prevalence*100:.1f})")
    axes[1].set_title("Kesinlik - Duyarlılık (Precision - Recall) Eğrisi", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Duyarlılık (Sensitivity / Recall)", fontsize=11)
    axes[1].set_ylabel("Pozitif Belirleyicilik P(PB) (Precision / PPV)", fontsize=11)
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(0.40, 1.04)
    axes[1].legend(loc="lower left", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig10_roc_egrisi_ve_auc_karsilastirma.png"), dpi=300)
    plt.close()

    # --- ŞEKİL 11: Optimal Kesim Noktası (Cut-off) ve Yanlış Negatif Maliyeti Analizi ---
    t_grid = np.linspace(0.08, 0.90, 83)
    sens_list, spec_list, ppv_list, npv_list, f1_list, j_list, yn_list, yp_list = [], [], [], [], [], [], [], []
    for t in t_grid:
        m = compute_diagnostic_metrics(y_test, rf_prob, float(t), "RF")
        sens_list.append(m["Duyarlılık / Recall (%)"])
        spec_list.append(m["Özgüllük / Specificity (%)"])
        ppv_list.append(m["Pozitif Belirleyicilik P(PB) / Precision (%)"])
        npv_list.append(m["Negatif Belirleyicilik P(NB) / NPV (%)"])
        f1_list.append(m["F1-Skoru (%)"])
        j_list.append(m["Youden İndeksi (J)"] * 100.0)
        yn_list.append(m["YN (Yanlış Negatif / FN)"])
        yp_list.append(m["YP (Yanlış Pozitif / FP)"])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    axes[0].plot(t_grid, sens_list, "-", color="#e34a33", linewidth=2.3, label="Duyarlılık (Sensitivity)")
    axes[0].plot(t_grid, spec_list, "-", color="#2b8cbe", linewidth=2.3, label="Özgüllük (Specificity)")
    axes[0].plot(t_grid, ppv_list, "--", color="#7570b3", linewidth=1.8, label="Pozitif Belirleyicilik P(PB)")
    axes[0].plot(t_grid, npv_list, "--", color="#1b9e77", linewidth=1.8, label="Negatif Belirleyicilik P(NB)")
    axes[0].plot(t_grid, j_list, "-.", color="#d95f02", linewidth=2.2, label="Youden İndeksi (J × 100)")

    axes[0].axvline(c_youden, color="#1b9e77", linestyle=":", linewidth=2, label=f"Youden Optimal (c* = {c_youden:.3f})")
    axes[0].axvline(c_clinical, color="#e34a33", linestyle=":", linewidth=2, label=f"Klinik Tarama Eşiği (c = {c_clinical:.3f})")
    axes[0].set_title("Olasılık Kesim Noktasına (Cut-off) Göre Tanı Testi Metriklerinin Değişimi", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Olasılık Kesim Noktası (Cut-off Eşiği, c)", fontsize=11)
    axes[0].set_ylabel("Performans Oranı (%)", fontsize=11)
    axes[0].set_ylim(20, 104)
    axes[0].legend(loc="lower left", fontsize=8.8)

    axes[1].plot(t_grid, yn_list, "o-", color="#e34a33", markersize=3.5, linewidth=2.3, label="Yanlış Negatif (YN / Gözden Kaçan Hasta Sayısı)")
    axes[1].plot(t_grid, yp_list, "s-", color="#2b8cbe", markersize=3.5, linewidth=2.3, label="Yanlış Pozitif (YP / Gereksiz Sevk Sayısı)")
    axes[1].axvline(0.50, color="gray", linestyle="--", linewidth=1.6, label="Standart Eşik (c = 0.50)")
    axes[1].axvline(c_youden, color="#1b9e77", linestyle=":", linewidth=2, label=f"Youden Optimal (c* = {c_youden:.3f})")
    axes[1].axvline(c_clinical, color="#e34a33", linestyle=":", linewidth=2, label=f"Klinik Tarama Eşiği (c = {c_clinical:.3f})")
    axes[1].set_title("Kesim Noktasına Göre Klinik Hata Maliyeti (Yanlış Negatif vs Yanlış Pozitif)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Olasılık Kesim Noktası (Cut-off Eşiği, c)", fontsize=11)
    axes[1].set_ylabel("Hatalı Sınıflandırılan Hasta Sayısı (n)", fontsize=11)
    axes[1].legend(loc="upper center", fontsize=9.2)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig11_optimal_kesim_noktasi_cutoff_analizi.png"), dpi=300)
    plt.close()


def main():
    print("=" * 90)
    print("BM492 - ADIM 4: MEDİKAL TANI TESTİ PERFORMANS ANALİZİ VE OPTİMAL KESİM NOKTASI (CRISP-DM 6)")
    print("=" * 90)

    # 1. Test Verilerini ve Kaydedilmiş Modelleri Yükle
    X_test_imp = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test_imputed.csv"))
    X_test_zscore = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test_zscore.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv"))["target"].to_numpy()

    rf_best = joblib.load(os.path.join(MODEL_DIR, "random_forest_best.pkl"))
    lr_best = joblib.load(os.path.join(MODEL_DIR, "logistic_regression_best.pkl"))
    dt_gini_best = joblib.load(os.path.join(MODEL_DIR, "decision_tree_gini_best.pkl"))
    dt_ent_best = joblib.load(os.path.join(MODEL_DIR, "decision_tree_entropy_best.pkl"))
    dt_unpruned = joblib.load(os.path.join(MODEL_DIR, "decision_tree_unpruned.pkl"))

    prob_dict = {
        "Random Forest (Ana Model)": rf_best.predict_proba(X_test_imp)[:, 1],
        "Lojistik Regresyon (Baz Model)": lr_best.predict_proba(X_test_zscore)[:, 1],
        "Karar Ağacı (Budanmış ID3/C4.5 - Entropi)": dt_ent_best.predict_proba(X_test_imp)[:, 1],
        "Karar Ağacı (Budanmış CART - Gini)": dt_gini_best.predict_proba(X_test_imp)[:, 1],
        "Karar Ağacı (Budanmamış CART)": dt_unpruned.predict_proba(X_test_imp)[:, 1],
    }

    # 2. Random Forest Kesim Noktası (Cut-off) Analizi
    cutoff_df, c_youden, c_clinical = analyze_cutoff_spectrum(y_test, prob_dict["Random Forest (Ana Model)"])
    print(f"\n1. RANDOM FOREST OPTİMAL KESİM NOKTASI (CUT-OFF) ANALİZİ:")
    print(f"   - Standart Kesim Noktası                   : c = 0.5000")
    print(f"   - Youden İndeksi Optimal Kesim Noktası (c*): c* = {c_youden:.4f}")
    print(f"   - Klinik Tarama (Düşük YN) Kesim Noktası   : c_klinik = {c_clinical:.4f}")
    print("\n   Kesim Noktası Değişim Tablosu:")
    print(cutoff_df.to_string(index=False))

    # 3. Tüm Modellerin ve Kesim Noktalarının Kapsamlı Medikal Tanı Testi Karşılaştırma Tablosu
    diagnostic_rows = [
        compute_diagnostic_metrics(y_test, prob_dict["Random Forest (Ana Model)"], 0.50, "Random Forest (Ana Model — Standart c=0.50)", rf_best.predict(X_test_imp)),
        compute_diagnostic_metrics(y_test, prob_dict["Random Forest (Ana Model)"], c_youden, f"Random Forest (Ana Model — Youden Optimal c*={c_youden:.4f})"),
        compute_diagnostic_metrics(y_test, prob_dict["Random Forest (Ana Model)"], c_clinical, f"Random Forest (Ana Model — Klinik Tarama [YN=0] c={c_clinical:.4f})"),
        compute_diagnostic_metrics(y_test, prob_dict["Lojistik Regresyon (Baz Model)"], 0.50, "Lojistik Regresyon (Baz Model — c=0.50)", lr_best.predict(X_test_zscore)),
        compute_diagnostic_metrics(y_test, prob_dict["Karar Ağacı (Budanmış ID3/C4.5 - Entropi)"], 0.50, "Karar Ağacı (Budanmış ID3/C4.5 Entropi — c=0.50)", dt_ent_best.predict(X_test_imp)),
        compute_diagnostic_metrics(y_test, prob_dict["Karar Ağacı (Budanmış CART - Gini)"], 0.50, "Karar Ağacı (Budanmış CART Gini — c=0.50)", dt_gini_best.predict(X_test_imp)),
        compute_diagnostic_metrics(y_test, prob_dict["Karar Ağacı (Budanmamış CART)"], 0.50, "Karar Ağacı (Budanmamış CART — c=0.50)", dt_unpruned.predict(X_test_imp)),
    ]

    diag_df = pd.DataFrame(diagnostic_rows)
    diag_df.to_csv(os.path.join(OUTPUT_DIR, "adim4_medikal_tani_testi_karsilastirma.csv"), index=False, encoding="utf-8-sig")

    print("\n2. MEDİKAL TANI TESTİ PERFORMANS METRİKLERİ KARŞILAŞTIRMA TABLOSU (TEST SETİ, n = 61):")
    print(diag_df.to_string(index=False))

    # 4. Grafikleri Üret
    generate_step4_figures(y_test, prob_dict, c_youden, c_clinical)

    # 5. JSON Özeti Kaydet (Adım 5 CDSS Prototipinde optimal kesim noktalarını doğrudan kullanmak için)
    step4_summary = {
        "n_test": int(len(y_test)),
        "n_test_healthy": int(np.sum(y_test == 0)),
        "n_test_disease": int(np.sum(y_test == 1)),
        "standard_threshold": 0.50,
        "youden_optimal_threshold": round(c_youden, 4),
        "clinical_screening_threshold": round(c_clinical, 4),
        "rf_standard_metrics": diagnostic_rows[0],
        "rf_youden_metrics": diagnostic_rows[1],
        "rf_clinical_metrics": diagnostic_rows[2],
    }
    with open(os.path.join(OUTPUT_DIR, "adim4_tani_testi_ozeti.json"), "w", encoding="utf-8") as f:
        json.dump(step4_summary, f, ensure_ascii=False, indent=2)

    print("\n3. ÜRETİLEN GRAFİKLER VE DOSYALAR:")
    print(f"   - {os.path.join(OUTPUT_DIR, 'adim4_medikal_tani_testi_karsilastirma.csv')}")
    print(f"   - {os.path.join(OUTPUT_DIR, 'adim4_cutoff_esik_analizi.csv')}")
    print(f"   - {os.path.join(OUTPUT_DIR, 'adim4_tani_testi_ozeti.json')}")
    print(f"   - {os.path.join(FIG_DIR, 'fig9_karisiklik_matrisleri_karsilastirma.png')}")
    print(f"   - {os.path.join(FIG_DIR, 'fig10_roc_egrisi_ve_auc_karsilastirma.png')}")
    print(f"   - {os.path.join(FIG_DIR, 'fig11_optimal_kesim_noktasi_cutoff_analizi.png')}")


if __name__ == "__main__":
    main()
