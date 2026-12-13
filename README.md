# Analisis Regresi Linear GDP per Kapita — World Development Indicators (WDI)

Analisis hubungan lima indikator sosial-ekonomi (akses listrik, keterbukaan
perdagangan, partisipasi pendidikan menengah, tingkat pengangguran, dan
urbanisasi) terhadap GDP per kapita, menggunakan data panel lintas-negara
World Bank World Development Indicators (WDI) 2014–2023. Proyek ini
membangun dan membandingkan model **Simple Linear Regression (SLR)** dan
**Multiple Linear Regression (MLR)**, menguji signifikansi penambahan
prediktor secara formal (uji-F bersarang), serta memeriksa asumsi klasik
OLS dan sensitivitas hasil terhadap strategi preprocessing.

Laporan lengkap (metodologi, hasil, pembahasan) berjudul
**"Analisis Regresi Linear Sederhana dan Berganda terhadap GDP per Kapita
Menggunakan Indikator World Development Indicators (WDI)"** disusun
terpisah dari repositori kode ini. README ini menjelaskan struktur kode dan cara
menjalankannya. **Skrip di folder bernomor 01–11 sudah diverifikasi
menghasilkan tabel inti yang tercantum di laporan tersebut** (koefisien
regresi, metrik evaluasi, uji asumsi klasik, uji-F bersarang) — **kecuali**
satu analisis yang dicatat secara eksplisit di bagian Keterbatasan di
bawah.

## Temuan Utama

- Model MLR (5 prediktor) secara signifikan mengungguli model SLR
  (1 prediktor): R² uji = 0,806 vs 0,638 (skala log GDP), dikonfirmasi
  dengan uji-F bersarang (F=240,44; p<0,001) — lihat
  `11_uji_signifikansi_slr_vs_mlr/`.
- `urban_population` dan `secondary_enrollment` adalah kontributor terbesar
  terhadap log GDP per kapita (lihat koefisien di
  `08_pembangunan_model/tabel_koefisien_regresi.csv`).
- Ditemukan **bias transformasi balik** saat membandingkan model skala log
  dengan model skala GDP asli — metrik R² pada skala GDP asli hasil
  back-transform jauh lebih bervariasi dibanding skala log (lihat
  `09_evaluasi_model/tabel_metrik_evaluasi.csv`).
- Multikolinearitas bukan masalah (VIF maksimum 2,507, lihat
  `05_hubungan_antarvariabel/vif_prediktor.csv`), tetapi model menunjukkan
  indikasi non-linearitas (Ramsey RESET) dan heteroskedastisitas
  (Breusch-Pagan) pada model utama — lihat
  `10_pemeriksaan_asumsi/tabel_uji_asumsi.csv`.

## Struktur Repositori

```
.
├── data/                             # Data sumber (seed) + seluruh output pipeline (lihat Catatan Data)
├── 01_pengumpulan_data/              # Ambil data mentah dari World Bank API
├── 02_pemeriksaan_data/              # Inspeksi & validasi kualitas data mentah
├── 03_persiapan_dataset/             # Bentuk wdi_country_only.csv & wdi_complete_case.csv
├── 04_eda_awal/                      # EDA awal (histogram, correlation matrix awal)
├── 05_hubungan_antarvariabel/        # Korelasi Pearson/Spearman & VIF (multikolinearitas)
├── 06_strategi_preprocessing/        # Outlier, transformasi target/prediktor, standardisasi
├── 07_pembagian_data/                # Dataset imputasi + time-based & country-based split
├── 08_pembangunan_model/             # Pemilihan transformasi fitur + model SLR/MLR final (M1-M6)
├── 09_evaluasi_model/                # Metrik evaluasi (R², Adj. R², MAE, MSE, RMSE)
├── 10_pemeriksaan_asumsi/            # Ramsey RESET, Breusch-Pagan, Shapiro-Wilk, leverage/Cook's D
├── 11_uji_signifikansi_slr_vs_mlr/   # Uji-F bersarang SLR vs MLR
├── laporan/                          # Soft file dari laporan hasil analisis
├── requirements.txt
└── .gitignore
```

### Urutan dan fungsi tiap skrip

| # | Folder | Skrip | Input | Output utama |
|---|---|---|---|---|
| 1 | `01_pengumpulan_data` | `download_wdi.py` | World Bank API (internet) | `wdi_raw_long.csv`, `wdi_raw_wide.csv` |
| 2 | `02_pemeriksaan_data` | `inspect_wdi.py`, `validate_wdi.py` | `wdi_raw_wide.csv` | *(cetak ke konsol saja)* |
| 3 | `03_persiapan_dataset` | `prepare_wdi.py` | `wdi_raw_wide.csv` | `wdi_country_only.csv`, `wdi_complete_case.csv` |
| 4 | `04_eda_awal` | `eda_wdi.py` | `wdi_complete_case.csv` | 3 grafik EDA (`eda_*.png`) |
| 5 | `05_hubungan_antarvariabel` | `analisis_hubungan_variabel.py` | `wdi_complete_case.csv` | `wdi_complete_case_fully_clean.csv`, korelasi Pearson/Spearman, `vif_prediktor.csv` (Tabel 6 laporan), heatmap & scatter plot |
| 6 | `06_strategi_preprocessing` | `preprocessing_final.py` | `wdi_complete_case_fully_clean.csv` | `wdi_final_preprocessed.csv`, `ringkasan_outlier.csv`, `evaluasi_transformasi_prediktor.csv`, `dokumentasi_keputusan_preprocessing.csv` |
| 7 | `07_pembagian_data` | `split_dataset.py` | `wdi_final_preprocessed.csv`, `wdi_country_only.csv` | `wdi_imputed_preprocessed.csv`, 8 file train/test (complete-case & imputed × time & country split), `ringkasan_split.csv` |
| 8 | `08_pembangunan_model` | `compare_transform.py` | `complete_case_country_train.csv` | `perbandingan_transformasi_prediktor.csv` (Tabel 2 laporan — pemilihan versi asli vs log untuk `trade_gdp`/`unemployment_rate`) |
| 8 | `08_pembangunan_model` | `build_models.py` | 8 file train/test dari folder 07 | `tabel_koefisien_regresi.csv` (Tabel 3), `tabel_prediksi_test_set.csv`, `ringkasan_spesifikasi_model.csv` (Tabel 4), `model_objects.pkl` — model **M1–M6** |
| 9 | `09_evaluasi_model` | `evaluate_models.py` | `tabel_prediksi_test_set.csv`, `ringkasan_spesifikasi_model.csv` | `tabel_metrik_evaluasi.csv` (R², Adj. R², MAE, MSE, RMSE — Tabel 5 laporan) |
| 10 | `10_pemeriksaan_asumsi` | `assumptions.py` | `model_objects.pkl`, `complete_case_country_train.csv`, `vif_prediktor.csv` | `tabel_uji_asumsi.csv` (Tabel 7 — RESET, Breusch-Pagan, Shapiro-Wilk), `observasi_berpengaruh_M1_utama_mlr.csv`, `observasi_berpengaruh_M2_utama_slr.csv` |
| 11 | `11_uji_signifikansi_slr_vs_mlr` | `slr_vs_mlr_ftest.py` | `model_objects.pkl` | `perbandingan_slr_vs_mlr_ringkasan.csv`, `perbandingan_slr_vs_mlr_ftest.txt` (uji-F bersarang, Bagian 3.2 laporan) |

> **Catatan:** `compare_transform.py` (folder 8) hanya bersifat informatif —
> pilihan versi `trade_gdp`/`unemployment_rate` (asli, bukan log) sudah
> ditetapkan langsung sebagai konstanta di dalam `build_models.py`, jadi
> `build_models.py` **tidak membaca** output `compare_transform.py` secara
> otomatis. Jalankan `compare_transform.py` terlebih dahulu hanya untuk
> memverifikasi dasar keputusan tersebut (Tabel 2 laporan).

**M1–M6** yang dibangun oleh `build_models.py`:

| Model | Dataset | Split | Target | Jenis |
|---|---|---|---|---|
| M1 (utama) | Complete-case | Country-based | log GDP | MLR (5 prediktor) |
| M2 (utama) | Complete-case | Country-based | log GDP | SLR (`secondary_enrollment`) |
| M3 (pembanding) | Complete-case | Time-based | log GDP | MLR |
| M4 (pembanding) | Imputed | Country-based | log GDP | MLR |
| M5 (pembanding) | Imputed | Time-based | log GDP | MLR |
| M6 (pembanding) | Complete-case | Country-based | GDP asli | MLR |

## Cara Menjalankan

```bash
pip install -r requirements.txt
```

**Opsi A — mulai dari data yang sudah tersedia (disarankan, tanpa internet):**
Dua file sumber (`wdi_complete_case.csv` dan `wdi_country_only.csv`) sudah
disertakan di `data/`, sehingga langsung bisa mulai dari tahap 5:

```bash
python 05_hubungan_antarvariabel/analisis_hubungan_variabel.py
python 06_strategi_preprocessing/preprocessing_final.py
python 07_pembagian_data/split_dataset.py
python 08_pembangunan_model/compare_transform.py
python 08_pembangunan_model/build_models.py
python 09_evaluasi_model/evaluate_models.py
python 10_pemeriksaan_asumsi/assumptions.py
python 11_uji_signifikansi_slr_vs_mlr/slr_vs_mlr_ftest.py
```

**Opsi B — reproduksi penuh dari awal (butuh internet):**
Jalankan tambahan `01_pengumpulan_data/download_wdi.py` lalu
`02_pemeriksaan_data/inspect_wdi.py`, `02_pemeriksaan_data/validate_wdi.py`,
`03_persiapan_dataset/prepare_wdi.py`, dan `04_eda_awal/eda_wdi.py` sebelum
urutan di atas. Perlu diketahui data World Bank API dapat sedikit berubah
seiring revisi, sehingga angka yang didapat mungkin tidak 100% identik
dengan laporan bila mengulang dari sini.

Setiap skrip otomatis menulis outputnya ke folder `data/` di root repo
(path relatif terhadap lokasi skrip, bukan terhadap direktori kerja saat
dijalankan), jadi skrip bisa dijalankan dari folder mana pun.

## Catatan Data

`data/` HANYA menyertakan dua file sumber (`wdi_complete_case.csv`,
`wdi_country_only.csv`) di git — seluruh file lain (dataset turunan, tabel
hasil, grafik, `model_objects.pkl`) diabaikan lewat `.gitignore` karena
semuanya reproducible dengan menjalankan skrip di atas secara berurutan.
Salinan/arsip (`.zip`) folder ini bisa saja menyertakan file tambahan yang
sebenarnya diabaikan git, seperti `wdi_raw_long.csv` dan `wdi_raw_wide.csv`
(output `download_wdi.py`), karena arsip diambil langsung dari direktori
kerja, bukan dari riwayat git.

## Keterbatasan

1. **Uji bias seleksi complete-case (negara berdata lengkap vs tidak
   lengkap) yang dibahas pada laporan BELUM memiliki skrip reproduksi di
   repositori ini.** Folder `06_strategi_preprocessing` saat ini hanya
   berisi `preprocessing_final.py` (penanganan outlier, transformasi
   target/prediktor, standardisasi) — tidak ada skrip uji beda statistik
   (mis. t-test/Mann-Whitney) antara negara dengan data lengkap vs tidak
   lengkap. Siapa pun yang ingin memverifikasi ulang angka terkait temuan
   tersebut di laporan perlu menambahkan skrip tersebut terlebih dahulu.
2. Pemeriksaan asumsi klasik baru dilakukan pada model utama (M1, M2),
   belum pada model pembanding (M3–M6).
3. Belum ada koreksi robust standard error (HC3) maupun transformasi
   non-linear, meski uji RESET mengindikasikan hal tersebut relevan.
4. Analisis bersifat cross-sectional pooled, belum memanfaatkan struktur
   panel (mis. fixed-effects per negara).
5. Interpretasi bersifat korelasional, bukan kausal.
