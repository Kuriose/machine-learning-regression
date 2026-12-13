"""
TAHAP 0 (lanjutan) - INSPEKSI DATA MENTAH
Pemeriksaan awal struktur, missing values, dan statistik deskriptif dasar
dari dataset hasil download_wdi.py.

Input <- ../data/wdi_raw_wide.csv
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

df = pd.read_csv(os.path.join(DATA_DIR, "wdi_raw_wide.csv"))

# 1. Informasi Dasar 
print("UKURAN DATASET")
print(df.shape)

print("\nINFORMASI DATASET")
df.info()


# 2. Missing Values
print("\nMISSING VALUES")

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": df.isna().mean() * 100
})

print(missing.sort_values(
    "missing_percent",
    ascending=False
))


# 3. JUMLAH NEGARA
print("\nJUMLAH NEGARA")
print(df["iso3"].nunique())


# 4. RENTANG TAHUN
print("\nRENTANG TAHUN")
print(df["year"].min(), "-", df["year"].max())


# 5. STATISTIK DESKRIPTIF
print("\nSTATISTIK DESKRIPTIF")
print(df.describe())


# 6. JUMLAH DATA LENGKAP
features = [
    "gdp_per_capita",
    "unemployment_rate",
    "electricity_access",
    "secondary_enrollment",
    "trade_gdp",
    "urban_population"
]

complete = df.dropna(subset=features)

print("\nDATA LENGKAP")
print("Observasi:", len(complete))
print("Negara:", complete["iso3"].nunique())
