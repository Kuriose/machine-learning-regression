"""
Perbandingan SLR vs MLR - Uji-F Bersarang (Nested F-test)
Membandingkan model M2 (SLR, 1 prediktor) yang tersarang (nested) di dalam
M1 (MLR, 5 prediktor), pada dataset & target yang identik (complete-case,
country-based split, target log_gdp_per_capita).

H0: keempat prediktor tambahan pada MLR (di luar secondary_enrollment)
    semuanya memiliki koefisien = 0 (SLR sudah cukup).
H1: minimal satu dari keempat prediktor tambahan tersebut signifikan
    (MLR memberikan nilai tambah dibanding SLR).

Jalankan setelah step1_build_models.py (membutuhkan model_objects.pkl).
"""
import pickle
import pandas as pd
from scipy import stats

import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

with open(f"{DATA_DIR}/model_objects.pkl", "rb") as f:
    models = pickle.load(f)

m_mlr = models["M1_utama_mlr"]   # model full/unrestricted (5 prediktor)
m_slr = models["M2_utama_slr"]   # model restricted (1 prediktor)

sse_full = m_mlr.ssr
sse_restricted = m_slr.ssr
df_full = m_mlr.df_resid
df_restricted = m_slr.df_resid
n_extra = df_restricted - df_full  # jumlah prediktor tambahan pada MLR

F = ((sse_restricted - sse_full) / n_extra) / (sse_full / df_full)
p_value = 1 - stats.f.cdf(F, n_extra, df_full)

print("=== Uji-F Bersarang: SLR (restricted) vs MLR (full) ===")
print(f"SSR restricted (SLR) : {sse_restricted:.4f}")
print(f"SSR full (MLR)       : {sse_full:.4f}")
print(f"df full (MLR)        : {df_full:.0f}")
print(f"df restricted (SLR)  : {df_restricted:.0f}")
print(f"Jumlah prediktor tambahan : {n_extra:.0f}")
print(f"F-statistic          : {F:.4f}")
print(f"p-value              : {p_value:.6f}")
print()
print("Ringkasan R2 & kriteria informasi (data latih):")
summary = pd.DataFrame([
    {"model": "SLR (M2)", "n_predictor": 1, "R2": m_slr.rsquared,
     "Adj_R2": m_slr.rsquared_adj, "AIC": m_slr.aic, "BIC": m_slr.bic},
    {"model": "MLR (M1)", "n_predictor": 5, "R2": m_mlr.rsquared,
     "Adj_R2": m_mlr.rsquared_adj, "AIC": m_mlr.aic, "BIC": m_mlr.bic},
])
print(summary.to_string(index=False))

kesimpulan = (
    "Tolak H0 -- penambahan prediktor pada MLR signifikan secara statistik (p<0.05)"
    if p_value < 0.05 else
    "Gagal tolak H0 -- tidak ada bukti cukup bahwa MLR lebih baik dari SLR"
)
print(f"\nKesimpulan (alpha=0.05): {kesimpulan}")

summary.to_csv(f"{DATA_DIR}/perbandingan_slr_vs_mlr_ringkasan.csv", index=False)
with open(f"{DATA_DIR}/perbandingan_slr_vs_mlr_ftest.txt", "w") as f:
    f.write(f"F={F:.4f}, df_tambahan={n_extra:.0f}, df_full={df_full:.0f}, p={p_value:.6f}\n{kesimpulan}\n")
print("\nTersimpan: perbandingan_slr_vs_mlr_ringkasan.csv, perbandingan_slr_vs_mlr_ftest.txt")
