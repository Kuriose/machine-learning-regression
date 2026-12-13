"""
TAHAP 0 (lanjutan) - VALIDASI KUALITAS DATA
Memeriksa identitas negara, duplikasi, dan distribusi (skewness) variabel
penelitian pada dataset mentah.

Input <- ../data/wdi_raw_wide.csv
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

df = pd.read_csv(os.path.join(DATA_DIR, "wdi_raw_wide.csv"))

# 1. Pemeriksaan identitas negara
print("=== IDENTITAS NEGARA ===")
print("Jumlah nama negara unik:", df["country"].nunique())
print("Jumlah ISO3 unik:", df["iso3"].nunique())
print("ISO3 kosong:", df["iso3"].isna().sum())

print("\nNegara dengan ISO3 kosong:")
print(
    df.loc[df["iso3"].isna(), "country"]
    .value_counts()
)

# 2. Pemeriksaan duplikasi
print("\n=== DUPLIKASI ===")

print(
    "Duplikasi country-year:",
    df.duplicated(subset=["country", "year"]).sum()
)

print(
    "Duplikasi ISO3-year:",
    df.dropna(subset=["iso3"])
      .duplicated(subset=["iso3", "year"]).sum()
)

# 3. Pemeriksaan distribusi target
print("\n=== DISTRIBUSI GDP PER CAPITA ===")

print(df["gdp_per_capita"].describe())

print(
    "\nSkewness GDP per capita:",
    df["gdp_per_capita"].skew()
)

# 4. Pemeriksaan distribusi variabel
features = [
    "gdp_per_capita",
    "unemployment_rate",
    "electricity_access",
    "secondary_enrollment",
    "trade_gdp",
    "urban_population"
]

print("\n=== SKEWNESS SELURUH VARIABEL ===")
print(df[features].skew())

# 5. Pemeriksaan data lengkap berdasarkan variabel
print("\n=== JUMLAH DATA LENGKAP ===")

for feature in features:
    print(
        feature,
        ":",
        df[feature].notna().sum()
    )

# 6. Pemeriksaan jumlah data per tahun
print("\n=== JUMLAH OBSERVASI PER TAHUN ===")
print(df["year"].value_counts().sort_index())
