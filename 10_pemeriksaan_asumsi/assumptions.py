"""
Pemeriksaan Asumsi dan Interpretasi
Fokus: model utama M1 (MLR, Complete-case, Country-based, Log GDP).
M2 (SLR) diperiksa lebih ringkas untuk pembanding.

Uji yang dilakukan:
  - Linearitas: Ramsey RESET test
  - Homoskedastisitas: Breusch-Pagan test
  - Normalitas residual: Shapiro-Wilk test + data Q-Q plot
  - Multikolinearitas: rujuk ulang VIF Tahap 2 (tidak dihitung ulang)
  - Observasi berpengaruh: leverage & Cook's distance
"""
import pickle
import json
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from scipy.stats import shapiro

import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

with open(f"{DATA_DIR}/model_objects.pkl", "rb") as f:
    models = pickle.load(f)

train_cc_country = pd.read_csv(f"{DATA_DIR}/complete_case_country_train.csv")

PREDICTORS_MLR = ["electricity_access", "trade_gdp", "secondary_enrollment",
                  "unemployment_rate", "urban_population"]

summary_rows = []
influence_tables = {}

for model_id, preds, label in [
    ("M1_utama_mlr", PREDICTORS_MLR, "Utama - MLR"),
    ("M2_utama_slr", ["secondary_enrollment"], "Utama - SLR"),
]:
    model = models[model_id]
    X = sm.add_constant(train_cc_country[preds])
    y = train_cc_country["log_gdp_per_capita"]
    resid = model.resid
    fitted = model.fittedvalues

    # 1. Linearitas - Ramsey RESET
    reset_res = linear_reset(model, power=3, use_f=True)

    # 2. Homoskedastisitas - Breusch-Pagan
    bp_stat, bp_pvalue, bp_f, bp_fpvalue = het_breuschpagan(resid, X)

    # 3. Normalitas residual - Shapiro-Wilk (sampel jika n besar, Shapiro max ~5000 ok di sini n~952)
    sw_stat, sw_pvalue = shapiro(resid)

    summary_rows.append({
        "model_id": model_id,
        "label": label,
        "n": int(model.nobs),
        "reset_F": reset_res.fvalue,
        "reset_p": reset_res.pvalue,
        "reset_kesimpulan": "Linear (gagal tolak H0)" if reset_res.pvalue > 0.05 else "Indikasi non-linearitas (tolak H0)",
        "breusch_pagan_LM": bp_stat,
        "breusch_pagan_p": bp_pvalue,
        "bp_kesimpulan": "Homoskedastis (gagal tolak H0)" if bp_pvalue > 0.05 else "Heteroskedastis (tolak H0)",
        "shapiro_W": sw_stat,
        "shapiro_p": sw_pvalue,
        "shapiro_kesimpulan": "Normal (gagal tolak H0)" if sw_pvalue > 0.05 else "Tidak normal (tolak H0)",
    })

    # 4. Observasi berpengaruh - leverage & Cook's distance
    infl = model.get_influence()
    leverage = infl.hat_matrix_diag
    cooks_d = infl.cooks_distance[0]
    n_obs, k = X.shape
    leverage_threshold = 2 * k / n_obs
    cooks_threshold = 4 / n_obs

    infl_df = train_cc_country[["country", "iso3", "year"]].copy()
    infl_df["model_id"] = model_id
    infl_df["leverage"] = leverage
    infl_df["cooks_distance"] = cooks_d
    infl_df["std_resid"] = resid / resid.std()
    infl_df["high_leverage"] = leverage > leverage_threshold
    infl_df["high_cooks_d"] = cooks_d > cooks_threshold
    infl_df["observasi_berpengaruh"] = infl_df["high_leverage"] & infl_df["high_cooks_d"]
    influence_tables[model_id] = infl_df

    print(f"=== {model_id} ({label}) ===")
    print(f"RESET: F={reset_res.fvalue:.3f}, p={reset_res.pvalue:.4f}")
    print(f"Breusch-Pagan: LM={bp_stat:.3f}, p={bp_pvalue:.4f}")
    print(f"Shapiro-Wilk: W={sw_stat:.4f}, p={sw_pvalue:.4f}")
    print(f"Threshold leverage={leverage_threshold:.4f}, threshold Cook's D={cooks_threshold:.4f}")
    n_high = infl_df["observasi_berpengaruh"].sum()
    print(f"Observasi berpengaruh (leverage tinggi DAN Cook's D tinggi): {n_high}")
    print(infl_df.sort_values("cooks_distance", ascending=False).head(10)[
        ["country", "year", "leverage", "cooks_distance", "std_resid"]
    ].to_string(index=False))
    print()

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(f"{DATA_DIR}/tabel_uji_asumsi.csv", index=False)
print("Tersimpan: tabel_uji_asumsi.csv")

for model_id, df in influence_tables.items():
    df.to_csv(f"{DATA_DIR}/observasi_berpengaruh_{model_id}.csv", index=False)
    print(f"Tersimpan: observasi_berpengaruh_{model_id}.csv")

# VIF rujukan ulang dari Tahap 2 (tidak dihitung ulang)
vif_df = pd.read_csv(f"{DATA_DIR}/vif_prediktor.csv")
print("\nVIF (rujuk ulang dari Tahap 2, prediktor untuk M1):")
print(vif_df[vif_df["prediktor"].isin(PREDICTORS_MLR)].to_string(index=False))
