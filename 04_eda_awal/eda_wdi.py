"""
TAHAP 0 (lanjutan) - EXPLORATORY DATA ANALYSIS (EDA) AWAL
Visualisasi distribusi variabel, perbandingan GDP asli vs log GDP, dan
correlation matrix awal pada dataset complete-case.

Input <- ../data/wdi_complete_case.csv
Output -> ../data/eda_distribusi_variabel.png, ../data/eda_gdp_vs_log_gdp.png,
          ../data/eda_correlation_matrix.png
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

df = pd.read_csv(os.path.join(DATA_DIR, "wdi_complete_case.csv"))

features = [
    "gdp_per_capita",
    "unemployment_rate",
    "electricity_access",
    "secondary_enrollment",
    "trade_gdp",
    "urban_population"
]

# 1. Histogram distribusi variabel
df[features].hist(
    figsize=(14, 10),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Distribusi Variabel WDI")
plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, "eda_distribusi_variabel.png"), bbox_inches="tight")
plt.show()

# 2. Perbandingan GDP asli dan GDP log
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.histplot(
    df["gdp_per_capita"],
    bins=30,
    kde=True,
    ax=axes[0]
)
axes[0].set_title("GDP per Capita")

sns.histplot(
    df["log_gdp_per_capita"],
    bins=30,
    kde=True,
    ax=axes[1]
)
axes[1].set_title("Log GDP per Capita")

plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, "eda_gdp_vs_log_gdp.png"), bbox_inches="tight")
plt.show()

# 3. Korelasi antarvariabel
correlation = df[features].corr()

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Correlation Matrix WDI")
plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, "eda_correlation_matrix.png"), bbox_inches="tight")
plt.show()
