"""
PENENTUAN STRATEGI PREPROCESSING FINAL
Input  : output_analisis/wdi_complete_case_fully_clean.csv
         (hasil Tahap 1 & 2 - sudah bersih dari sisa agregat World Bank,
          152 negara individual, 1.196 observasi)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# 0. Konfigurasi
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
INPUT_PATH = os.path.join(DATA_DIR, "wdi_complete_case_fully_clean.csv")
OUTPUT_DIR = DATA_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

TARGET = "gdp_per_capita"
TARGET_LOG = "log_gdp_per_capita"
PREDICTORS = [
    "unemployment_rate",
    "electricity_access",
    "secondary_enrollment",
    "trade_gdp",
    "urban_population",
]
LABELS = {
    "gdp_per_capita": "GDP per Capita",
    "log_gdp_per_capita": "Log GDP per Capita",
    "unemployment_rate": "Unemployment Rate (%)",
    "electricity_access": "Access to Electricity (%)",
    "secondary_enrollment": "Secondary School Enrollment (%)",
    "trade_gdp": "Trade (% of GDP)",
    "urban_population": "Urban Population (%)",
}

decisions_log = []  # dokumentasi keputusan, dicetak & disimpan di akhir

def log_decision(point, finding, decision):
    decisions_log.append({"poin": point, "temuan": finding, "keputusan": decision})

# Pemeriksaan Outlier dan Observasi Ekstrem PEMERIKSAAN OUTLIER & OBSERVASI EKSTREM
def check_outliers(df: pd.DataFrame):
    print("\n################ PEMERIKSAAN OUTLIER ################")
    cols = [TARGET] + PREDICTORS
    rows = []

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask_iqr = (df[col] < lower) | (df[col] > upper)

        z = np.abs(stats.zscore(df[col]))
        mask_z = z > 3

        rows.append({
            "variabel": col,
            "outlier_IQR (n)": int(mask_iqr.sum()),
            "outlier_IQR (%)": round(100 * mask_iqr.mean(), 2),
            "outlier_zscore>3 (n)": int(mask_z.sum()),
            "batas_bawah_IQR": round(lower, 2),
            "batas_atas_IQR": round(upper, 2),
        })

        sns.boxplot(x=df[col], ax=axes[i], color="skyblue")
        axes[i].set_title(f"{LABELS.get(col, col)}", fontsize=10)

    for j in range(len(cols), len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "boxplot_outlier.png"), bbox_inches="tight")
    plt.close(fig)

    outlier_table = pd.DataFrame(rows)
    print(outlier_table.to_string(index=False))
    outlier_table.to_csv(os.path.join(OUTPUT_DIR, "ringkasan_outlier.csv"), index=False)

    # Tampilkan negara-negara dengan GDP per capita paling ekstrem (atas & bawah)
    extreme_high = df.nlargest(5, TARGET)[["country", "year", TARGET]]
    extreme_low = df.nsmallest(5, TARGET)[["country", "year", TARGET]]
    print("\n5 observasi GDP per capita tertinggi:")
    print(extreme_high.to_string(index=False))
    print("\n5 observasi GDP per capita terendah:")
    print(extreme_low.to_string(index=False))

    log_decision(
        "3. Outlier & observasi ekstrem",
        "Outlier IQR terbanyak pada GDP per capita & trade_gdp (lihat ringkasan_outlier.csv). "
        "Nilai ekstrem umumnya berasal dari negara kaya-kecil (GDP tinggi) atau negara dengan "
        "perdagangan sangat terbuka (trade_gdp > 100%), bukan kesalahan input data.",
        "Outlier TIDAK dihapus dari dataset. Nilai-nilai ekstrem ini mencerminkan karakteristik "
        "ekonomi riil (mis. negara kecil dengan trade/GDP tinggi, atau negara berpendapatan sangat "
        "tinggi). Observasi ini tetap dipertahankan untuk tahap modeling, namun akan diperiksa "
        "kembali sebagai observasi berpengaruh (leverage/Cook's distance) setelah model regresi "
        "terbentuk pada Tahap 7 (Pemeriksaan Asumsi)."
    )
    return outlier_table

# Perbandingan Target (GDP Asli vs Log GDP)
def compare_targets(df: pd.DataFrame):
    print("\n################ GDP ASLI vs LOG GDP ################")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    sns.histplot(df[TARGET], kde=True, ax=axes[0, 0], color="salmon")
    axes[0, 0].set_title(f"Histogram {LABELS[TARGET]} (skew={df[TARGET].skew():.3f})")

    sns.histplot(df[TARGET_LOG], kde=True, ax=axes[0, 1], color="seagreen")
    axes[0, 1].set_title(f"Histogram {LABELS[TARGET_LOG]} (skew={df[TARGET_LOG].skew():.3f})")

    stats.probplot(df[TARGET], dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q Plot - GDP per Capita (asli)")

    stats.probplot(df[TARGET_LOG], dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("Q-Q Plot - Log GDP per Capita")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "perbandingan_target_gdp.png"), bbox_inches="tight")
    plt.close(fig)

    # Shapiro-Wilk test normalitas (indikatif, bukan penentu mutlak untuk n besar)
    shapiro_raw = stats.shapiro(df[TARGET])
    shapiro_log = stats.shapiro(df[TARGET_LOG])

    result = pd.DataFrame([
        {"target": "GDP per Capita (asli)", "skewness": df[TARGET].skew(),
         "shapiro_W": shapiro_raw.statistic, "shapiro_p": shapiro_raw.pvalue},
        {"target": "Log GDP per Capita", "skewness": df[TARGET_LOG].skew(),
         "shapiro_W": shapiro_log.statistic, "shapiro_p": shapiro_log.pvalue},
    ])
    print(result.to_string(index=False))
    result.to_csv(os.path.join(OUTPUT_DIR, "perbandingan_target_gdp.csv"), index=False)

    log_decision(
        "4. Target: GDP asli vs log GDP",
        f"Skewness GDP asli = {df[TARGET].skew():.3f} (miring kanan kuat) turun menjadi "
        f"{df[TARGET_LOG].skew():.3f} setelah transformasi log (mendekati simetris). "
        f"Uji Shapiro-Wilk kedua target tetap signifikan (p < 0.05) karena ukuran sampel besar, "
        f"tetapi statistik W log GDP ({shapiro_log.statistic:.3f}) lebih mendekati 1 dibanding "
        f"GDP asli ({shapiro_raw.statistic:.3f}), menandakan distribusi lebih mendekati normal.",
        "Log GDP per capita dipilih sebagai TARGET UTAMA untuk model regresi, karena residual "
        "model dengan target yang lebih simetris cenderung lebih memenuhi asumsi normalitas & "
        "homoskedastisitas OLS. GDP per capita asli tetap disertakan sebagai target PEMBANDING "
        "(Model A' / B' versi skala asli) sesuai rencana Tahap 5, dengan hasil prediksi log yang "
        "ditransformasi balik (exp) saat evaluasi di Tahap 6 agar metrik tidak mencampur skala."
    )
    return result

# Kebutuhan Transformasi Prediktor
def evaluate_predictor_transform(df: pd.DataFrame):
    print("\n################ TRANSFORMASI PREDIKTOR ################")
    rows = []
    transformed_cols = {}

    for col in PREDICTORS:
        skew_before = df[col].skew()
        # Semua prediktor bernilai positif (lihat pemeriksaan data), aman untuk log
        log_col = np.log(df[col])
        skew_after = log_col.skew()

        improved = abs(skew_after) < abs(skew_before)
        recommend = improved and abs(skew_before) > 1.0  # hanya rekomendasikan jika awalnya cukup skewed

        rows.append({
            "prediktor": col,
            "skew_sebelum": round(skew_before, 3),
            "skew_setelah_log": round(skew_after, 3),
            "log_memperbaiki_skew": improved,
            "rekomendasi_transformasi": "Ya" if recommend else "Tidak",
        })

        if recommend:
            transformed_cols[f"{col}_log"] = log_col

    transform_table = pd.DataFrame(rows)
    print(transform_table.to_string(index=False))
    transform_table.to_csv(os.path.join(OUTPUT_DIR, "evaluasi_transformasi_prediktor.csv"), index=False)

    recommended = transform_table.loc[transform_table["rekomendasi_transformasi"] == "Ya", "prediktor"].tolist()

    log_decision(
        "5. Transformasi prediktor",
        "Hanya 'trade_gdp' dan 'unemployment_rate' yang memiliki |skewness| awal > 1 DAN "
        "transformasi log terbukti mengurangi skewness tersebut. 'electricity_access', "
        "'secondary_enrollment', dan 'urban_population' adalah variabel persentase yang "
        "terkonsentrasi mendekati batas atas (ceiling ~100%), sehingga transformasi log "
        "kurang relevan secara substantif (tetap bounded, tidak benar-benar mengubah bentuk "
        "sebaran mendekati 100%).",
        f"Variabel {recommended} ditransformasi log dan ditambahkan sebagai kolom baru "
        f"(contoh: 'trade_gdp_log'). Dataset final menyertakan KEDUA versi (asli & log) "
        "untuk masing-masing variabel ini, agar dapat dibandingkan performanya saat modeling "
        "(Tahap 5), bukan otomatis menggantikan versi asli. Prediktor lain dipertahankan dalam "
        "skala aslinya (%)."
    )
    return transform_table, transformed_cols

# Kebutuhan Standardisasi / Normalisasi
def evaluate_standardization(df: pd.DataFrame):
    print("\n################ STANDARDISASI / NORMALISASI ################")

    ranges = df[PREDICTORS].agg(["min", "max", "mean", "std"]).T
    print(ranges.round(2))

    log_decision(
        "6. Standardisasi / normalisasi",
        "Kelima prediktor memiliki skala yang sangat berbeda (unemployment_rate 0-34 vs "
        "trade_gdp 15-426). Untuk OLS / Multiple Linear Regression biasa, standardisasi TIDAK "
        "wajib secara statistik - ia tidak mengubah nilai R-squared, prediksi, atau "
        "signifikansi, hanya mengubah skala koefisien.",
        "Standardisasi (z-score) TIDAK diterapkan pada dataset modeling utama, agar koefisien "
        "regresi tetap dalam satuan asli dan mudah diinterpretasikan (mis. 'kenaikan 1 persen "
        "poin urban population'). Namun, skrip ini tetap menyediakan versi standardized "
        "('<kolom>_z') sebagai dataset OPSIONAL/PEMBANDING, untuk kebutuhan membandingkan "
        "besar pengaruh relatif (standardized coefficient) antarprediktor pada Tahap 7."
    )

    standardized = df[PREDICTORS].apply(lambda s: (s - s.mean()) / s.std())
    standardized.columns = [f"{c}_z" for c in PREDICTORS]
    return standardized

# Main
def main():
    df = pd.read_csv(INPUT_PATH)
    print(f"[INFO] Dataset dimuat: {df.shape[0]} baris, {df['country'].nunique()} negara individual.")

    check_outliers(df)
    compare_targets(df)
    transform_table, transformed_cols = evaluate_predictor_transform(df)
    standardized = evaluate_standardization(df)

    # Susun dataset FINAL untuk eksperimen (Output Tahap 3)
    df_final = df.copy()
    for name, series in transformed_cols.items():
        df_final[name] = series
    df_final = pd.concat([df_final, standardized], axis=1)

    final_path = os.path.join(OUTPUT_DIR, "wdi_final_preprocessed.csv")
    df_final.to_csv(final_path, index=False)

    decisions_df = pd.DataFrame(decisions_log)
    decisions_path = os.path.join(OUTPUT_DIR, "dokumentasi_keputusan_preprocessing.csv")
    decisions_df.to_csv(decisions_path, index=False)

    print("\n\n################ RINGKASAN KEPUTUSAN PREPROCESSING ################")
    for d in decisions_log:
        print(f"\n[{d['poin']}]")
        print(f"  Temuan    : {d['temuan']}")
        print(f"  Keputusan : {d['keputusan']}")

    print(f"\n[INFO] Dataset final (untuk Tahap 4/5): {final_path}")
    print(f"[INFO] Kolom dataset final: {list(df_final.columns)}")
    print(f"[INFO] Dokumentasi keputusan: {decisions_path}")

if __name__ == "__main__":
    main()
