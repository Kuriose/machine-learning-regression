"""
TAHAP 0 - PENGUMPULAN DATA
Mengambil enam indikator World Development Indicators (WDI) dari World Bank
API untuk periode 2014-2023, seluruh negara serta entitas agregat (akan
disaring pada tahap berikutnya).

Output -> ../data/wdi_raw_long.csv, ../data/wdi_raw_wide.csv
"""

import os
import requests
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

# 1. Konfigurasi Dataset
START_YEAR = 2014
END_YEAR = 2023

INDICATORS = {
    "NY.GDP.PCAP.PP.KD": "gdp_per_capita",
    "SL.UEM.TOTL.ZS": "unemployment_rate",
    "EG.ELC.ACCS.ZS": "electricity_access",
    "SE.SEC.ENRR": "secondary_enrollment",
    "NE.TRD.GNFS.ZS": "trade_gdp",
    "SP.URB.TOTL.IN.ZS": "urban_population"
}

BASE_URL = (
    "https://api.worldbank.org/v2/country/all/indicator/"
    + ";".join(INDICATORS.keys())
)

PARAMS = {
    "source": 2,
    "date": f"{START_YEAR}:{END_YEAR}",
    "format": "json",
    "per_page": 20000
}

# 2. Mengambil Data dari API 
def fetch_wdi():

    response = requests.get(
        BASE_URL,
        params=PARAMS,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    metadata = result[0]
    total_pages = metadata["pages"]

    records = []

    for page in range(1, total_pages + 1):

        params = PARAMS.copy()
        params["page"] = page

        response = requests.get(
            BASE_URL,
            params=params,
            timeout=120
        )

        response.raise_for_status()

        page_data = response.json()

        if len(page_data) < 2:
            continue

        for item in page_data[1]:

            # Mengabaikan agregat regional/global
            region = item.get("region") or {}

            if region.get("id") == "NA":
                continue

            records.append({
                "country": item["country"]["value"],
                "iso3": item["countryiso3code"],
                "year": int(item["date"]),
                "indicator_code": item["indicator"]["id"],
                "indicator": item["indicator"]["value"],
                "value": item["value"]
            })

    return pd.DataFrame(records)

# 3. Membentuk Dataset
df_long = fetch_wdi()

df_wide = df_long.pivot_table(
    index=["country", "iso3", "year"],
    columns="indicator_code",
    values="value",
    aggfunc="first"
).reset_index()

df_wide = df_wide.rename(
    columns=INDICATORS
)

# 4. Menyimpan Data
df_long.to_csv(
    os.path.join(DATA_DIR, "wdi_raw_long.csv"),
    index=False
)

df_wide.to_csv(
    os.path.join(DATA_DIR, "wdi_raw_wide.csv"),
    index=False
)

print("Pengambilan data selesai!")
print("Jumlah baris:", len(df_wide))
print("Jumlah kolom:", len(df_wide.columns))

print("\nLima baris pertama:")
print(df_wide.head())
