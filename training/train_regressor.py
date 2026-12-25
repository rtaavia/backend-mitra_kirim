import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def main() -> None:
    # Siapkan lokasi file.
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    csv_path = project_dir / "data" / "transaksi.csv"
    models_dir = project_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"1/7 Memuat data dari {csv_path}")
    df = pd.read_csv(csv_path)

    print("2/7 Menghapus kolom yang tidak digunakan / berisiko leakage")
    timestamp = pd.to_datetime(df["timestamp_transaksi"])
    df["tahun_transaksi"] = timestamp.dt.year
    df["bulan_transaksi"] = timestamp.dt.month
    df["hari_transaksi"] = timestamp.dt.day
    df = df.drop(
        columns=[
            # identifier & teks bebas
            "transaksi_id",
            "teks_ulasan_konsumen",
            "panjang_karakter_ulasan",
            "jumlah_kata_ulasan",
            "penalaran_konsumen_cot",
            "posterior_confidence",
            # sudah dipecah jadi tahun/bulan/hari
            "timestamp_transaksi",
            # komponen rumus nilai netto -> leakage bila dipakai sebagai fitur
            "nilai_transaksi_bruto_idr",
            "diskon_voucher_platform_idr",
            "ongkos_kirim_riil_idr",
            "subsidi_gratis_ongkir_idr",
            # target tugas lain (klasifikasi churn) — bukan fitur regresi
            "kategori_risiko_churn",
        ]
    )

    print("3/7 Memisahkan fitur dan target")
    target = "nilai_transaksi_netto_idr"
    X = df.drop(columns=[target])
    y = df[target]
    kolom_kategorikal = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    print("4/7 Membuat pipeline dan melatih model")
    model = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "kategori",
                            OneHotEncoder(handle_unknown="ignore"),
                            kolom_kategorikal,
                        )
                    ],
                    remainder="passthrough",
                ),
            ),
            (
                "reg",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=15,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    print("5/7 Mengevaluasi model")
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = r2_score(y_test, y_pred)
    metrics = {
        "mae": float(mae),
        "rmse": rmse,
        "r2_score": float(r2),
    }
    print(f"MAE  : {mae:,.0f}")
    print(f"RMSE : {rmse:,.0f}")
    print(f"R²   : {r2:.4f}")

    print("6/7 Feature importance (top 10)")
    feature_names = model.named_steps["prep"].get_feature_names_out()
    importances = model.named_steps["reg"].feature_importances_
    top = sorted(
        zip(feature_names, importances), key=lambda x: x[1], reverse=True
    )[:10]
    for name, imp in top:
        print(f"  {name}: {imp:.4f}")

    print("7/7 Menyimpan model dan hasil evaluasi")
    joblib.dump(model, models_dir / "churn_reg.joblib")
    with (models_dir / "metrics_reg.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(f"Model dan metrik tersimpan di {models_dir}")


if __name__ == "__main__":
    main()
