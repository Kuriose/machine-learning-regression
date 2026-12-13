"""
Pembangunan Model

Prediktor MLR (5, skala asli): electricity_access, trade_gdp, secondary_enrollment,
unemployment_rate, urban_population.
Versi trade_gdp & unemployment_rate yang dipakai: ASLI (bukan log), berdasarkan
perbandingan AIC/R2 pada step0 (AIC asli=1198.6 vs terbaik lainnya=1211.1+).
"""
import json
import pandas as pd
import numpy as np
import statsmodels.api as sm

import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUT_DIR = DATA_DIR  # simpan output di folder data yang sama, konsisten dgn inventaris laporan

PREDICTORS_MLR = ["electricity_access", "trade_gdp", "secondary_enrollment",
                  "unemployment_rate", "urban_population"]
PREDICTOR_SLR = "secondary_enrollment"

MODEL_SPECS = [
    dict(id="M1_utama_mlr", label="Utama - MLR (Complete-case, Country-based, Log GDP)",
         dataset="complete_case", split="country", target="log_gdp_per_capita",
         model_type="MLR", peran="utama"),
    dict(id="M2_utama_slr", label="Utama - SLR (Complete-case, Country-based, Log GDP)",
         dataset="complete_case", split="country", target="log_gdp_per_capita",
         model_type="SLR", peran="utama"),
    dict(id="M3_sens_time", label="Pembanding - MLR (Complete-case, Time-based, Log GDP)",
         dataset="complete_case", split="time", target="log_gdp_per_capita",
         model_type="MLR", peran="pembanding_split"),
    dict(id="M4_sens_imputed_country", label="Pembanding - MLR (Imputed, Country-based, Log GDP)",
         dataset="imputed", split="country", target="log_gdp_per_capita",
         model_type="MLR", peran="pembanding_dataset"),
    dict(id="M5_sens_imputed_time", label="Pembanding - MLR (Imputed, Time-based, Log GDP)",
         dataset="imputed", split="time", target="log_gdp_per_capita",
         model_type="MLR", peran="pembanding_dataset_split"),
    dict(id="M6_sens_gdp_asli", label="Pembanding - MLR (Complete-case, Country-based, GDP Asli)",
         dataset="complete_case", split="country", target="gdp_per_capita",
         model_type="MLR", peran="pembanding_target"),
]

FILE_MAP = {
    ("complete_case", "country"): ("complete_case_country_train.csv", "complete_case_country_test.csv"),
    ("complete_case", "time"):    ("complete_case_time_train.csv", "complete_case_time_test.csv"),
    ("imputed", "country"):       ("imputed_country_train.csv", "imputed_country_test.csv"),
    ("imputed", "time"):          ("imputed_time_train.csv", "imputed_time_test.csv"),
}

coef_rows = []
pred_rows = []
model_objects = {}

for spec in MODEL_SPECS:
    train_f, test_f = FILE_MAP[(spec["dataset"], spec["split"])]
    train = pd.read_csv(f"{DATA_DIR}/{train_f}")
    test = pd.read_csv(f"{DATA_DIR}/{test_f}")

    preds = PREDICTORS_MLR if spec["model_type"] == "MLR" else [PREDICTOR_SLR]
    target = spec["target"]

    X_train = sm.add_constant(train[preds])
    y_train = train[target]
    model = sm.OLS(y_train, X_train).fit()
    model_objects[spec["id"]] = model

    X_test = sm.add_constant(test[preds], has_constant="add")
    y_pred = model.predict(X_test)

    # Simpan koefisien
    for term, coef in model.params.items():
        coef_rows.append({
            "model_id": spec["id"],
            "label": spec["label"],
            "peran": spec["peran"],
            "dataset": spec["dataset"],
            "split": spec["split"],
            "target": target,
            "model_type": spec["model_type"],
            "term": term,
            "coef": coef,
            "std_err": model.bse[term],
            "p_value": model.pvalues[term],
        })

    # Persamaan regresi (string)
    eq_terms = [f"{model.params['const']:.4f}"]
    for p in preds:
        sign = "+" if model.params[p] >= 0 else "-"
        eq_terms.append(f"{sign} {abs(model.params[p]):.4f}*{p}")
    equation = f"{target} = " + " ".join(eq_terms)

    # Simpan prediksi test set
    for idx, row in test.iterrows():
        pred_rows.append({
            "model_id": spec["id"],
            "country": row["country"],
            "iso3": row["iso3"],
            "year": row["year"],
            "y_true": row[target],
            "y_pred": y_pred.loc[idx],
        })

    print(f"[{spec['id']}] {spec['label']}")
    print(f"   n_train={int(model.nobs)}, R2={model.rsquared:.4f}, Adj_R2={model.rsquared_adj:.4f}")
    print(f"   Persamaan: {equation}")
    print()

coef_df = pd.DataFrame(coef_rows)
pred_df = pd.DataFrame(pred_rows)

coef_df.to_csv(f"{OUT_DIR}/tabel_koefisien_regresi.csv", index=False)
pred_df.to_csv(f"{OUT_DIR}/tabel_prediksi_test_set.csv", index=False)

# Simpan ringkasan spesifikasi model
spec_df = pd.DataFrame(MODEL_SPECS)
spec_df["predictors"] = spec_df["model_type"].apply(
    lambda t: ", ".join(PREDICTORS_MLR) if t == "MLR" else PREDICTOR_SLR
)
spec_df.to_csv(f"{OUT_DIR}/ringkasan_spesifikasi_model.csv", index=False)

print("Tersimpan: tabel_koefisien_regresi.csv, tabel_prediksi_test_set.csv, ringkasan_spesifikasi_model.csv")

# Simpan model objects (pickle) untuk dipakai di Tahap 6 & 7
import pickle
with open(f"{OUT_DIR}/model_objects.pkl", "wb") as f:
    pickle.dump(model_objects, f)
print("Tersimpan: model_objects.pkl (untuk Tahap 6-7)")
