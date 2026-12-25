# Backend Mitra Kirim — Peta Alur Lengkap

Dokumentasi internal: struktur, alur data, model, training, dan semua endpoint API.

---

## 1. Big Picture

```
CSV (data/transaksi.csv)
   │
   ├── OFFLINE ──► training/train_*.py ──► models/*.joblib  (model "otak")
   │
   └── ONLINE ───► FastAPI (main.py) ──► Flutter app
                        │
                        ├── dataset.py   → endpoint data & statistik (query CSV)
                        ├── predict.py   → endpoint AI (panggil .joblib)
                        ├── chat.py      → endpoint chat (Gemini + fallback lokal)
                        └── auth.py      → login/register JWT
```

Dua mode kerja:

- **Offline/training** — script dijalankan manual berkali-kali untuk "mengajar" model. Hasilnya file `.joblib`.
- **Online/serving** — `uvicorn main:app` menyala terus; tiap request dari app diproses real-time.

---

## 2. Struktur Folder

```
backend mitra_kirim/
├── data/
│   ├── transaksi.csv      ← dataset 5.000 baris (simple random sample dari 10.000)
│   ├── users.json         ← user terdaftar (hash PBKDF2, di-gitignore)
│   └── otp.json           ← OTP forgot password
│
├── training/
│   ├── train_model.py     ← training KLASIFIKASI churn → churn_clf.joblib
│   └── train_regressor.py ← training REGRESI nilai netto → churn_reg.joblib
│
├── models/                ← output training ("otak" yang sudah jadi)
│   ├── churn_clf.joblib   ← pipeline: OneHotEncoder + RandomForestClassifier
│   ├── churn_reg.joblib   ← pipeline: OneHotEncoder + RandomForestRegressor
│   ├── churn_classes.json ← label kelas: ["Kritis","Rendah","Sedang","Tinggi"]
│   ├── metrics.json       ← rapor klasifikasi (acc/precision/recall/F1)
│   └── metrics_reg.json   ← rapor regresi (MAE/RMSE/R²)
│
├── dataset.py             ← load_data() + apply_filters() + provinsi_pairs()
├── predict.py             ← router /api/predict/* (load model sekali di startup)
├── main.py                ← FastAPI app + semua endpoint data/stats/routes/meta
├── chat.py                ← router /api/chat (intent matching + Gemini)
├── auth.py                ← router /api/auth/* (JWT, OTP, users.json)
├── requirements.txt
└── tests/
```

---

## 3. Alur TRAINING (offline)

Dua script dengan struktur sama, beda target & model.

### `training/train_model.py` → klasifikasi churn

Target `y` = `kategori_risiko_churn` (4 kelas).

```
1. Load CSV
2. Drop kolom terlarang:
   - identifier/teks: transaksi_id, teks_ulasan_konsumen,
     panjang_karakter_ulasan, jumlah_kata_ulasan,
     penalaran_konsumen_cot, posterior_confidence
   - leakage: skor_loyalitas_pelanggan (target diturunkan darinya!),
     rasio_efektivitas_diskon
   - outcome pasca-kirim (baru diketahui setelah transaksi):
     rating_produk, status_repeat_order,
     status_keterlambatan_pengiriman, durasi_pengiriman_hari
3. timestamp_transaksi → tahun/bulan/hari_transaksi
4. X = semua kolom fitur, y = kategori_risiko_churn
5. train_test_split 80/20 + stratify=y (jaga rasio kelas)
6. Pipeline: ColumnTransformer(OneHotEncoder utk kolom object)
             → RandomForestClassifier(300 trees, class_weight="balanced")
7. Evaluasi di TEST SET: accuracy, precision, recall, F1
   → simpan churn_clf.joblib + churn_classes.json + metrics.json
```

### `training/train_regressor.py` → regresi nilai transaksi

Target `y` = `nilai_transaksi_netto_idr` (angka rupiah).

```
1. Load CSV
2. Drop kolom:
   - identifier/teks (sama seperti di atas)
   - timestamp_transaksi → dipecah jadi tahun/bulan/hari
   - komponen rumus netto (LEAKAGE — jangan jadi fitur):
     nilai_transaksi_bruto_idr, diskon_voucher_platform_idr,
     ongkos_kirim_riil_idr, subsidi_gratis_ongkir_idr
   - target tugas lain: kategori_risiko_churn
3. train_test_split 80/20 TANPA stratify (regresi)
4. Pipeline sama, tapi RandomForestRegressor
   (n_estimators=300, max_depth=15)
5. Evaluasi TEST SET: MAE, RMSE, R²
   → simpan churn_reg.joblib + metrics_reg.json
```

### Konsep kunci training

| Konsep | Arti |
|---|---|
| **Leakage** | Fitur yang "mengetahui jawaban" → metrik palsu tinggi. Contoh nyata: `kategori_risiko_churn` deterministik dari rating+repeat+status kirim, dan dari skor loyalitas. |
| **OneHotEncoder** | Kolom teks ("JNE", "Shopee") → deretan 0/1. `handle_unknown="ignore"` supaya kategori baru saat predict tidak error. |
| **Pipeline** | Prep + model dibekukan jadi satu file `.joblib` → predict tinggal `model.predict(df)`. |
| **Stratify** | Split yang menjaga proporsi kelas (penting untuk klasifikasi tidak seimbang). |
| **random_state=42** | Hasil training reproducible. |

---

## 4. Alur PREDICT (online)

File `predict.py` — dua endpoint POST, keduanya butuh JWT.

```
Request JSON (field transaksi)
   → PredictRequest (pydantic, extra field diizinkan)
   → _prepare(payload, model)
        • Ambil kolom yang DIHARAPKAN model
          (feature_names_in_ dari pipeline — tidak bisa salah daftar)
        • timestamp_transaksi → tahun/bulan/hari
        • kolom kategorikal → string ('' kalau kosong)
        • kolom numerik → float (0 kalau kosong)
   → model.predict(X) / predict_proba(X)
   → response JSON
```

| Endpoint | Model | Output |
|---|---|---|
| `POST /api/predict/churn` | churn_clf | `{prediksi, probabilitas:{Kritis,Rendah,Sedang,Tinggi}}` |
| `POST /api/predict/netto` | churn_reg | `{prediksi_nilai_transaksi: <angka>}` |

Catatan: kedua model pakai fitur berbeda — churn sengaja TIDAK pakai outcome pasca-kirim (anti-leakage), netto boleh pakai semua. Satu payload boleh dikirim ke dua endpoint; backend otomatis pilih kolom yang relevan.

---

## 5. Semua Endpoint API (`/docs`)

Base URL dev: `http://127.0.0.1:8000`

### Auth — `auth.py`

| Method | Path | Auth | Fungsi |
|---|---|---|---|
| POST | `/api/auth/register` | publik | Daftar user (hash PBKDF2 → users.json) |
| POST | `/api/auth/login` | publik | Login → JWT access_token |
| GET | `/api/auth/me` | token | Profil user yang login |
| POST | `/api/auth/forgot-password` | publik | Kirim OTP ke email |
| POST | `/api/auth/reset-password` | publik | Reset password pakai OTP |

### Data & statistik — `main.py`

| Method | Path | Auth | Fungsi |
|---|---|---|---|
| GET | `/api/health` | publik | Cek server hidup + jumlah baris |
| GET | `/api/meta/filters` | token | Semua nilai unik untuk dropdown filter |
| GET | `/api/meta/provinsi-asal` | token | Daftar provinsi penjual di dataset |
| GET | `/api/meta/provinsi-tujuan?asal=X` | token | Daftar provinsi pembeli yang punya rute data untuk asal X (+ jumlah transaksi per tujuan) |
| GET | `/api/meta/data-coverage?kategori=&provinsi=` | publik | Cek data ada untuk kombinasi (dipakai saat register) |
| GET | `/api/stats/summary` | token | KPI ringkas (total transaksi, rating, %repeat, ongkir, durasi) + filter opsional |
| GET | `/api/stats/charts` | token | Agregat untuk chart (per kategori/platform/kurir/status/churn + scatter durasi-rating) |
| GET | `/api/routes/stats?asal=&tujuan=` | token | Statistik rute untuk Kalkulator Ongkir (ongkir median, durasi, kurir terbaik, distribusi churn, per_kurir) |
| GET | `/api/reviews` | token | Ulasan konsumen (filter rating/repeat/kategori) |
| GET | `/api/transactions` | token | List transaksi + paginasi + filter |

### Predict — `predict.py`

| Method | Path | Auth | Fungsi |
|---|---|---|---|
| POST | `/api/predict/churn` | token | Prediksi kategori churn + probabilitas |
| POST | `/api/predict/netto` | token | Prediksi nilai transaksi netto |

### Chat — `chat.py`

| Method | Path | Auth | Fungsi |
|---|---|---|---|
| POST | `/api/chat` | token | Asisten AI: intent matching lokal → konteks dataset → Gemini (fallback jawaban template) |

---

## 6. Cara Menjalankan

```powershell
cd "backend mitra_kirim"
uvicorn main:app --reload --port 8000
# docs interaktif: http://127.0.0.1:8000/docs
```

Training ulang model:

```powershell
python training/train_model.py      # klasifikasi churn
python training/train_regressor.py  # regresi nilai netto
```

---

## 7. Alur End-to-End (contoh: user hitung ongkir di app)

```
Flutter: user pilih asal "Jawa Tengah"
   → GET /api/meta/provinsi-tujuan?asal=Jawa+Tengah
   → dropdown tujuan terisi hanya rute yang ada data

Flutter: user pilih tujuan "Papua" → tekan Hitung
   → GET /api/routes/stats?asal=Jawa+Tengah&tujuan=Papua
       → statistik rute (ongkir median, durasi, kurir, risiko)
   → GET /api/transactions?provinsi_penjual=...&provinsi_pembeli=...
       → data mentah untuk agregasi kurir di client
   → POST /api/predict/churn      → prediksi kelas churn + probabilitas
   → POST /api/predict/netto      → estimasi nilai transaksi
   → tampil semua di Kalkulator
```

---

## 8. Cheat Sheet Masalah Umum

| Gejala | Kemungkinan | Fix |
|---|---|---|
| 401 di endpoint data | Token expired | Login ulang |
| 404 di /api/predict/* | Server versi lama / salah branch | Restart uvicorn, cek `git branch` |
| 500 TypeError isnan | Kolom kategorikal bukan string | Sudah difix di `update_bug_predict` — pastikan branch itu ter-pull |
| Model predict aneh | Field kosong diisi 0/'' | Kirim field relevan selengkap mungkin |
| Accuracy churn 1.0 | Kembali ada leakage | Cek `skor_loyalitas_pelanggan` & outcome pasca-kirim tidak jadi fitur |
