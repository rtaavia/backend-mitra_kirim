"""Router prediksi Mitra Kirim — klasifikasi churn & regresi nilai transaksi.

Kedua model disimpan sebagai Pipeline utuh (preprocessor + estimator),
jadi input cukup DataFrame mentah dengan kolom yang sama seperti training.
Model dimuat SEKALI saat module di-import — jangan load di dalam endpoint.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict

from auth import get_current_user

router = APIRouter(prefix="/api/predict", tags=["predict"])

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

_churn_clf = joblib.load(MODELS_DIR / "churn_clf.joblib")
_churn_reg = joblib.load(MODELS_DIR / "churn_reg.joblib")
_CHURN_CLASSES = json.loads(
    (MODELS_DIR / "churn_classes.json").read_text(encoding="utf-8")
)


class PredictRequest(BaseModel):
    """Fitur transaksi apa adanya — field ekstra di luar training diabaikan."""

    model_config = ConfigDict(extra="allow")


def _expected_columns(model) -> list[str]:
    """Kolom yang persis dipakai saat training (sudah termasuk hasil
    feature engineering seperti tahun/bulan/hari transaksi)."""
    return list(model.named_steps["prep"].feature_names_in_)


def _categorical_columns(model) -> set[str]:
    """Kolom yang di-one-hot encoding saat training — sisanya numerik."""
    prep = model.named_steps["prep"]
    transformer = prep.named_transformers_.get("kategori")
    if transformer is None:
        return set()
    return set(transformer.feature_names_in_)


def _prepare(payload: dict, model) -> pd.DataFrame:
    """Ubah payload JSON → DataFrame 1 baris dengan kolom sesuai model.

    - Kolom di luar kebutuhan model dibuang
    - `timestamp_transaksi` dipecah jadi tahun/bulan/hari transaksi
    - Kolom yang dibutuhkan tapi tidak dikirim diisi 0 (numerik) / '' (kategorikal)
    - Kolom non-kategorikal dipaksa numerik (client bisa kirim "185000")
    """
    expected = _expected_columns(model)
    kategorikal = _categorical_columns(model)
    data = dict(payload)
    data.pop("timestamp_transaksi", None)

    ts = pd.to_datetime(payload.get("timestamp_transaksi"), errors="coerce")
    if pd.notna(ts):
        data["tahun_transaksi"] = int(ts.year)
        data["bulan_transaksi"] = int(ts.month)
        data["hari_transaksi"] = int(ts.day)

    row = {col: data.get(col) for col in expected}
    df = pd.DataFrame([row])
    for col in expected:
        if col in kategorikal:
            # OneHotEncoder butuh string — nilai kosong jadi '' dan
            # otomatis diabaikan handle_unknown="ignore" saat transform
            df[col] = df[col].fillna("").astype(str)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


@router.post("/churn", dependencies=[Depends(get_current_user)])
def predict_churn(req: PredictRequest):
    """Prediksi kategori risiko churn + probabilitas per kelas.

    Catatan: model ini hanya memakai fitur PRA-pengiriman (rating, repeat
    order, status kirim sengaja tidak dipakai karena baru diketahui setelah
    transaksi — menghindari data leakage).
    """
    X = _prepare(req.model_dump(), _churn_clf)
    kelas = _churn_clf.predict(X)[0]
    proba = _churn_clf.predict_proba(X)[0]
    return {
        "prediksi": str(kelas),
        "probabilitas": {
            str(cls): round(float(p), 4)
            for cls, p in zip(_CHURN_CLASSES, proba)
        },
    }


@router.post("/netto", dependencies=[Depends(get_current_user)])
def predict_netto(req: PredictRequest):
    """Prediksi nilai transaksi netto (regresi Random Forest).

    Fitur yang dipakai berbeda dengan /churn — model ini boleh memakai
    data lengkap transaksi termasuk hasil pengiriman.
    """
    X = _prepare(req.model_dump(), _churn_reg)
    prediksi = float(_churn_reg.predict(X)[0])
    return {"prediksi_nilai_transaksi": round(prediksi)}
