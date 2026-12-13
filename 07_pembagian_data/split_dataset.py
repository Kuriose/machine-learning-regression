"""
PEMBAGIAN TRAINING DAN TESTING
- Strategi split  : TIME-BASED dan COUNTRY-BASED (dibandingkan, dua-duanya dijalankan)
- Dataset         : Complete-case DAN dataset imputasi (disiapkan sekaligus)

Langkah:
  1. Membangun dataset imputasi penuh (225 negara) dari wdi_country_only.csv,
     memakai strategi 'interpolasi per-negara' yang direkomendasikan di Tahap 3,
     lalu menambahkan rekayasa fitur yang sama dengan dataset complete-case
     (log target, log prediktor skewed, versi standardized) agar keduanya
     setara dan siap dipakai di Tahap 5.
  2. Menjalankan TIME-BASED split (train 2014-2021, test 2022-2023) dan
     COUNTRY-BASED split (80:20, distratifikasi kuartil GDP negara) pada
     KEDUA dataset -> total 4 kombinasi train/test.
  3. Validasi: memastikan tidak ada kebocoran data (no leakage) pada
     masing-masing strategi.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUTPUT_DIR = DATA_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "gdp_per_capita"
TARGET_LOG = "log_gdp_per_capita"
PREDICTORS = [
    "unemployment_rate", "electricity_access", "secondary_enrollment",
    "trade_gdp", "urban_population",
]
LOG_TRANSFORM_PREDICTORS = ["unemployment_rate", "trade_gdp"]  # keputusan Tahap 3 Poin 5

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

# 1. Bangun Dataset Imputasi Penuh (interpolasi per-negara)
def build_imputed_dataset():
    df = pd.read_csv(os.path.join(DATA_DIR, "wdi_country_only.csv"))
    df = df.loc[~df["country"].isin(WB_AGGREGATE_ENTITIES)].copy()
    df = df.sort_values(["country", "year"]).reset_index(drop=True)

    research_vars = [TARGET] + PREDICTORS
    df[research_vars] = (
        df.groupby("country")[research_vars]
        .apply(lambda g: g.interpolate(method="linear", limit_direction="both"))
        .reset_index(drop=True)
    )
    df[research_vars] = df[research_vars].fillna(df[research_vars].median())

    assert df[research_vars].isna().sum().sum() == 0, "Masih ada missing value setelah imputasi!"

    # Rekayasa fitur yang SAMA dengan wdi_final_preprocessed.csv (Tahap 3)
    df[TARGET_LOG] = np.log(df[TARGET])
    for col in LOG_TRANSFORM_PREDICTORS:
        df[f"{col}_log"] = np.log(df[col])
    for col in PREDICTORS:
        df[f"{col}_z"] = (df[col] - df[col].mean()) / df[col].std()

    out_path = os.path.join(OUTPUT_DIR, "wdi_imputed_preprocessed.csv")
    df.to_csv(out_path, index=False)
    print(f"[INFO] Dataset imputasi penuh dibuat: {df.shape[0]} baris, {df['country'].nunique()} negara "
          f"-> disimpan ke {out_path}")
    return df

# 2. Strategti Split
def time_based_split(df: pd.DataFrame, cutoff_year: int = 2022):
    train = df[df["year"] < cutoff_year].copy()
    test = df[df["year"] >= cutoff_year].copy()
    return train, test


def country_based_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    country_gdp = df.groupby("country")[TARGET].mean()
    # Stratifikasi berdasarkan kuartil GDP negara, agar test set tidak kebetulan
    # berisi mayoritas negara kaya/miskin saja
    quartile = pd.qcut(country_gdp, 4, labels=False, duplicates="drop")

    train_countries, test_countries = train_test_split(
        country_gdp.index, test_size=test_size, random_state=random_state,
        stratify=quartile,
    )
    train = df[df["country"].isin(train_countries)].copy()
    test = df[df["country"].isin(test_countries)].copy()
    return train, test

# 3. Validasi (No Leakage) dan Ringkasan 
def validate_and_summarize(name: str, train: pd.DataFrame, test: pd.DataFrame, strategy: str):
    issues = []
    if strategy == "country_based":
        overlap = set(train["country"]) & set(test["country"])
        if overlap:
            issues.append(f"ADA KEBOCORAN: {len(overlap)} negara muncul di train & test: {sorted(overlap)[:5]}...")
    elif strategy == "time_based":
        overlap_years = set(train["year"]) & set(test["year"])
        if overlap_years:
            issues.append(f"ADA KEBOCORAN: tahun {sorted(overlap_years)} muncul di train & test")

    status = "OK - tidak ada kebocoran" if not issues else " | ".join(issues)

    summary = {
        "dataset": name,
        "strategi": strategy,
        "n_train": len(train),
        "n_test": len(test),
        "negara_train": train["country"].nunique(),
        "negara_test": test["country"].nunique(),
        "tahun_train": f"{train['year'].min()}-{train['year'].max()}",
        "tahun_test": f"{test['year'].min()}-{test['year'].max()}",
        "mean_gdp_train": round(train[TARGET].mean(), 2),
        "mean_gdp_test": round(test[TARGET].mean(), 2),
        "validasi": status,
    }
    return summary

# Main
def main():
    complete_case = pd.read_csv(os.path.join(DATA_DIR, "wdi_final_preprocessed.csv"))
    imputed = build_imputed_dataset()

    datasets = {
        "Complete-case": complete_case,
        "Imputed (interpolasi per-negara)": imputed,
    }

    summaries = []
    for ds_name, df in datasets.items():
        # --- Time-based ---
        train_t, test_t = time_based_split(df)
        summaries.append(validate_and_summarize(ds_name, train_t, test_t, "time_based"))
        prefix = "complete_case" if ds_name == "Complete-case" else "imputed"
        train_t.to_csv(os.path.join(OUTPUT_DIR, f"{prefix}_time_train.csv"), index=False)
        test_t.to_csv(os.path.join(OUTPUT_DIR, f"{prefix}_time_test.csv"), index=False)

        # --- Country-based ---
        train_c, test_c = country_based_split(df)
        summaries.append(validate_and_summarize(ds_name, train_c, test_c, "country_based"))
        train_c.to_csv(os.path.join(OUTPUT_DIR, f"{prefix}_country_train.csv"), index=False)
        test_c.to_csv(os.path.join(OUTPUT_DIR, f"{prefix}_country_test.csv"), index=False)

    summary_df = pd.DataFrame(summaries)
    print("\n================ RINGKASAN 4 KOMBINASI TRAIN/TEST SPLIT ================")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "ringkasan_split.csv"), index=False)

    print(f"\n[INFO] Semua file train/test tersimpan di folder: {OUTPUT_DIR}/")
    print("[INFO] Daftar file yang dihasilkan:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"   - {f}")

if __name__ == "__main__":
    main()
