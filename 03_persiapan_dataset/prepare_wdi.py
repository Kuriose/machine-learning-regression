"""
TAHAP 0 (lanjutan) - PERSIAPAN DATASET
Mengeluarkan agregat kelompok pendapatan yang tidak memiliki ISO3,
memastikan tidak ada duplikasi, lalu membentuk dua dataset:
  - wdi_country_only.csv   (negara + agregat yang masih punya ISO3, masih ada missing)
  - wdi_complete_case.csv  (hanya baris tanpa nilai kosong)

Input  <- ../data/wdi_raw_wide.csv
Output -> ../data/wdi_country_only.csv, ../data/wdi_complete_case.csv
"""

import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Membaca dataset hasil download
df = pd.read_csv(os.path.join(DATA_DIR, "wdi_raw_wide.csv"))

# Variabel penelitian
features = [
    "gdp_per_capita",
    "unemployment_rate",
    "electricity_access",
    "secondary_enrollment",
    "trade_gdp",
    "urban_population"
]

# 1. Menghapus agregat kelompok pendapatan (yang TIDAK punya ISO3)
df_country = df.dropna(subset=["iso3"]).copy()

# 2. Memastikan tidak ada duplikasi
df_country = df_country.drop_duplicates(
    subset=["iso3", "year"]
)

# 3. Membuat dataset complete-case
df_complete = df_country.dropna(
    subset=features
).copy()

# 4. Memeriksa hasil
print("=== DATASET NEGARA INDIVIDUAL ===")
print("Jumlah baris:", len(df_country))
print("Jumlah negara:", df_country["iso3"].nunique())
print("Rentang tahun:",
      df_country["year"].min(),
      "-",
      df_country["year"].max())

print("\n=== MISSING VALUES ===")
print(df_country[features].isna().sum())

print("\n=== DATASET COMPLETE-CASE ===")
print("Jumlah observasi:", len(df_complete))
print("Jumlah negara:", df_complete["iso3"].nunique())

print("\n=== SKEWNESS ===")
print(df_complete[features].skew())

# 5. Membuat target log untuk eksperimen
df_complete["log_gdp_per_capita"] = np.log(
    df_complete["gdp_per_capita"]
)

print("\nSkewness GDP asli:",
      df_complete["gdp_per_capita"].skew())

print("Skewness GDP log:",
      df_complete["log_gdp_per_capita"].skew())

# 6. Menyimpan dataset
df_country.to_csv(
    os.path.join(DATA_DIR, "wdi_country_only.csv"),
    index=False
)

df_complete.to_csv(
    os.path.join(DATA_DIR, "wdi_complete_case.csv"),
    index=False
)

print("\nDataset berhasil disimpan!")
