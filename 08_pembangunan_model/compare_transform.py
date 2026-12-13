"""
Membandingkan versi asli vs log untuk trade_gdp dan
unemployment_rate (Poin 5 dokumentasi preprocessing), untuk memutuskan versi
mana yang dipakai pada model utama (Complete-case x Country-based x Log GDP x MLR).
"""
import pandas as pd
import statsmodels.api as sm
import itertools

import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

train = pd.read_csv(f"{DATA_DIR}/complete_case_country_train.csv")

base_preds = ["electricity_access", "secondary_enrollment", "urban_population"]
variants = {
    "trade_gdp": ["trade_gdp", "trade_gdp_log"],
    "unemployment_rate": ["unemployment_rate", "unemployment_rate_log"],
}

y = train["log_gdp_per_capita"]

results = []
for trade_v, unemp_v in itertools.product(variants["trade_gdp"], variants["unemployment_rate"]):
    preds = base_preds + [trade_v, unemp_v]
    X = sm.add_constant(train[preds])
    model = sm.OLS(y, X).fit()
    results.append({
        "trade_gdp_version": trade_v,
        "unemployment_version": unemp_v,
        "R2": model.rsquared,
        "Adj_R2": model.rsquared_adj,
        "AIC": model.aic,
        "BIC": model.bic,
    })

res_df = pd.DataFrame(results).sort_values("AIC")
print(res_df.to_string(index=False))
res_df.to_csv(f"{DATA_DIR}/perbandingan_transformasi_prediktor.csv", index=False)
print("\nSaved: perbandingan_transformasi_prediktor.csv")
