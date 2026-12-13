"""
Evaluasi Model
Menghitung R2, Adjusted R2, MAE, MSE, RMSE pada test set untuk tiap model dari
Tahap 5. Untuk model dengan target log_gdp_per_capita, metrik dihitung dua kali:
  (a) pada skala log (skala pemodelan asli)
  (b) pada skala GDP asli (dollar), setelah transformasi balik exp(), supaya
      bisa dibandingkan apel-ke-apel dengan M6 (yang targetnya GDP asli).
"""
import pandas as pd
import numpy as np

import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

pred_df = pd.read_csv(f"{DATA_DIR}/tabel_prediksi_test_set.csv")
spec_df = pd.read_csv(f"{DATA_DIR}/ringkasan_spesifikasi_model.csv")

def metrics(y_true, y_pred, n_predictors):
    resid = y_true - y_pred
    n = len(y_true)
    sse = np.sum(resid ** 2)
    sst = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - sse / sst
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - n_predictors - 1)
    mae = np.mean(np.abs(resid))
    mse = np.mean(resid ** 2)
    rmse = np.sqrt(mse)
    return dict(n=n, R2=r2, Adj_R2=adj_r2, MAE=mae, MSE=mse, RMSE=rmse)

n_pred_map = dict(zip(
    spec_df["id"],
    spec_df["model_type"].apply(lambda t: 5 if t == "MLR" else 1)
))

rows = []
for model_id, g in pred_df.groupby("model_id"):
    target = spec_df.loc[spec_df["id"] == model_id, "target"].iloc[0]
    label = spec_df.loc[spec_df["id"] == model_id, "label"].iloc[0]
    np_ = n_pred_map[model_id]

    if target == "log_gdp_per_capita":
        # skala log (native)
        m_log = metrics(g["y_true"], g["y_pred"], np_)
        m_log["skala"] = "log_gdp_per_capita"
        m_log["model_id"] = model_id
        m_log["label"] = label
        rows.append(m_log)

        # skala asli (back-transform exp)
        y_true_orig = np.exp(g["y_true"])
        y_pred_orig = np.exp(g["y_pred"])
        m_orig = metrics(y_true_orig, y_pred_orig, np_)
        m_orig["skala"] = "gdp_per_capita (back-transform exp)"
        m_orig["model_id"] = model_id
        m_orig["label"] = label
        rows.append(m_orig)
    else:
        m = metrics(g["y_true"], g["y_pred"], np_)
        m["skala"] = "gdp_per_capita (asli)"
        m["model_id"] = model_id
        m["label"] = label
        rows.append(m)

eval_df = pd.DataFrame(rows)[["model_id", "label", "skala", "n", "R2", "Adj_R2", "MAE", "MSE", "RMSE"]]
eval_df = eval_df.sort_values(["model_id", "skala"])
pd.set_option("display.width", 160)
print(eval_df.to_string(index=False))

eval_df.to_csv(f"{DATA_DIR}/tabel_metrik_evaluasi.csv", index=False)
print("\nTersimpan: tabel_metrik_evaluasi.csv")
