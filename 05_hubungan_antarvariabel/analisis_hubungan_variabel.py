"""
ANALISIS HUBUNGAN ANTARVARIABEL & PEMERIKSAAN MULTIKOLINEARITAS
Tahap ini melanjutkan Laporan Progres EDA:
  - Tahap 1: Analisis Hubungan Antarvariabel (Pearson, Spearman, Scatter Plot)
  - Tahap 2: Pemeriksaan Multikolinearitas (Correlation Matrix Prediktor, VIF)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
import os


# 0. KONFIGURASI
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
INPUT_PATH = os.path.join(DATA_DIR, "wdi_complete_case.csv")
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
    "gdp_per_capita": "GDP per Capita (PPP, konstan 2021 US$)",
    "log_gdp_per_capita": "Log GDP per Capita",
    "unemployment_rate": "Unemployment Rate (%)",
    "electricity_access": "Access to Electricity (%)",
    "secondary_enrollment": "Secondary School Enrollment (%)",
    "trade_gdp": "Trade (% of GDP)",
    "urban_population": "Urban Population (%)",
}

# Daftar entitas agregat World Bank yang MASIH memiliki kode ISO3
# (region, kelompok pendapatan versi lama/IDA-IBRD, kelompok demografi, dsb).
# Daftar ini sebaiknya dicek ulang terhadap daftar resmi "Aggregates" World Bank
# (https://databank.worldbank.org -> Country / Metadata) bila ada indikator baru.
WB_AGGREGATE_ENTITIES = [
    "Africa Eastern and Southern", "Arab World", "Central Europe and the Baltics",
    "Early-demographic dividend", "East Asia & Pacific",
    "East Asia & Pacific (IDA & IBRD countries)",
    "East Asia & Pacific (excluding high income)", "Euro area",
    "Europe & Central Asia (IDA & IBRD countries)",
    "Europe & Central Asia (excluding high income)", "European Union",
    "Heavily indebted poor countries (HIPC)", "IBRD only", "IDA & IBRD total",
    "IDA only", "IDA total", "Late-demographic dividend",
    "Latin America & Caribbean", "Latin America & Caribbean (excluding high income)",
    "Latin America & the Caribbean (IDA & IBRD countries)",
    "Least developed countries: UN classification", "Low & middle income",
    "Middle East, North Africa, Afghanistan & Pakistan", "Middle income",
    "North America", "OECD members", "Other small states",
    "Pacific island small states", "Post-demographic dividend", "Small states",
    "South Asia", "South Asia (IDA & IBRD)", "Sub-Saharan Africa",
    "Sub-Saharan Africa (IDA & IBRD countries)",
    "Sub-Saharan Africa (excluding high income)", "World",
]

# 1. Memuat dan Membersihkan Data
def load_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    n_before = len(df)
    n_country_before = df["country"].nunique()

    mask_aggregate = df["country"].isin(WB_AGGREGATE_ENTITIES)
    print(f"[INFO] Entitas agregat tersisa yang ditemukan: {df.loc[mask_aggregate, 'country'].nunique()}")
    print(f"[INFO] Baris agregat yang akan dikeluarkan     : {mask_aggregate.sum()}")

    df_clean = df.loc[~mask_aggregate].copy()

    print("\n=== Ringkasan Pembersihan Tambahan ===")
    print(f"Baris sebelum   : {n_before}  | Negara/entitas sebelum: {n_country_before}")
    print(f"Baris sesudah   : {len(df_clean)}  | Negara individual asli: {df_clean['country'].nunique()}")
    print("=" * 45)

    return df_clean

# 2. Statistik Deskriptif Singkat (verifikasi pasca pembersihan)
def quick_describe(df: pd.DataFrame):
    cols = [TARGET] + PREDICTORS
    desc = df[cols].describe().T
    desc["skewness"] = df[cols].skew()
    print("\n=== Statistik Deskriptif (setelah pembersihan agregat) ===")
    print(desc.round(2))
    desc.round(3).to_csv(os.path.join(OUTPUT_DIR, "statistik_deskriptif_bersih.csv"))

# 3. Korelasi Pearson dan Spearman 
def correlation_analysis(df: pd.DataFrame):
    cols = [TARGET, TARGET_LOG] + PREDICTORS

    pearson_corr = df[cols].corr(method="pearson")
    spearman_corr = df[cols].corr(method="spearman")

    pearson_corr.round(3).to_csv(os.path.join(OUTPUT_DIR, "korelasi_pearson.csv"))
    spearman_corr.round(3).to_csv(os.path.join(OUTPUT_DIR, "korelasi_spearman.csv"))

    # Tabel ringkas: korelasi tiap prediktor terhadap target (+ p-value)
    rows = []
    for col in PREDICTORS:
        pear_r, pear_p = stats.pearsonr(df[col], df[TARGET])
        spear_r, spear_p = stats.spearmanr(df[col], df[TARGET])
        pear_r_log, pear_p_log = stats.pearsonr(df[col], df[TARGET_LOG])
        rows.append({
            "prediktor": col,
            "pearson_r (vs GDP)": round(pear_r, 3),
            "pearson_p": round(pear_p, 4),
            "spearman_rho (vs GDP)": round(spear_r, 3),
            "spearman_p": round(spear_p, 4),
            "pearson_r (vs log GDP)": round(pear_r_log, 3),
        })
    summary = pd.DataFrame(rows).sort_values("pearson_r (vs GDP)", key=abs, ascending=False)
    print("\n=== Ringkasan Korelasi Prediktor terhadap GDP per Capita ===")
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(OUTPUT_DIR, "ringkasan_korelasi_vs_target.csv"), index=False)

    # Heatmap Pearson
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.heatmap(pearson_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                ax=axes[0], cbar_kws={"shrink": 0.8})
    axes[0].set_title("Correlation Matrix - Pearson")
    sns.heatmap(spearman_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                ax=axes[1], cbar_kws={"shrink": 0.8})
    axes[1].set_title("Correlation Matrix - Spearman")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "heatmap_korelasi.png"), bbox_inches="tight")
    plt.close(fig)

    return pearson_corr, spearman_corr, summary

# 4. Scatter Plot Prediktor vs Target
def scatter_plots(df: pd.DataFrame, target_col: str, filename: str):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, col in enumerate(PREDICTORS):
        ax = axes[i]
        sns.regplot(
            data=df, x=col, y=target_col, ax=ax,
            scatter_kws={"alpha": 0.4, "s": 18},
            line_kws={"color": "red"},
        )
        r, _ = stats.pearsonr(df[col], df[target_col])
        ax.set_title(f"{LABELS[col]}\nPearson r = {r:.3f}", fontsize=10)
        ax.set_xlabel(LABELS[col], fontsize=9)
        ax.set_ylabel(LABELS[target_col], fontsize=9)

    # Sembunyikan subplot kosong (6 slot, 5 prediktor)
    for j in range(len(PREDICTORS), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), bbox_inches="tight")
    plt.close(fig)

# 5. Multikolinearitas (Correlation Matrix Prediktor + VIF)
def multicollinearity_check(df: pd.DataFrame):
    X = df[PREDICTORS].copy()

    # Correlation matrix antar-prediktor
    pred_corr = X.corr(method="pearson")
    print("\n=== Correlation Matrix Antar-Prediktor (Pearson) ===")
    print(pred_corr.round(3))

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(pred_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix Antar-Prediktor")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "heatmap_korelasi_prediktor.png"), bbox_inches="tight")
    plt.close(fig)

    # VIF membutuhkan konstanta (intercept) agar hasilnya valid
    X_vif = X.assign(const=1.0)
    vif_data = pd.DataFrame({
        "prediktor": X.columns,
        "VIF": [
            variance_inflation_factor(X_vif.values, i)
            for i in range(len(X.columns))
        ],
    }).sort_values("VIF", ascending=False)

    print("\n=== Variance Inflation Factor (VIF) ===")
    print(vif_data.to_string(index=False))
    print("\nPanduan interpretasi umum VIF:")
    print("  VIF < 5   : multikolinearitas rendah/tidak mengkhawatirkan")
    print("  5 <= VIF < 10 : multikolinearitas moderat, perlu diperhatikan")
    print("  VIF >= 10 : multikolinearitas tinggi, pertimbangkan penanganan")

    vif_data.round(3).to_csv(os.path.join(OUTPUT_DIR, "vif_prediktor.csv"), index=False)
    return pred_corr, vif_data

# Main
def main():
    df = load_clean_data(INPUT_PATH)
    quick_describe(df)

    print("\n\n################ TAHAP 1: ANALISIS HUBUNGAN ANTARVARIABEL ################")
    correlation_analysis(df)
    scatter_plots(df, TARGET, "scatter_prediktor_vs_gdp.png")
    scatter_plots(df, TARGET_LOG, "scatter_prediktor_vs_log_gdp.png")

    print("\n\n################ TAHAP 2: PEMERIKSAAN MULTIKOLINEARITAS ################")
    multicollinearity_check(df)

    # Simpan dataset yang sudah dibersihkan dari sisa agregat, untuk tahap berikutnya
    clean_path = os.path.join(OUTPUT_DIR, "wdi_complete_case_fully_clean.csv")
    df.to_csv(clean_path, index=False)
    print(f"\n[INFO] Dataset bersih (tanpa sisa agregat) disimpan ke: {clean_path}")
    print(f"[INFO] Semua output (tabel & grafik) tersimpan di folder: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
