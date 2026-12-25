import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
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
    df = df.drop(
        columns=[
            # identifier & teks bebas
            "transaksi_id",
            "teks_ulasan_konsumen",
            "panjang_karakter_ulasan",
            "jumlah_kata_ulasan",
            "penalaran_konsumen_cot",
            "posterior_confidence",
            # target churn diturunkan dari skor loyalitas -> leakage bila
            # skor loyalitas tetap jadi fitur (accuracy jadi palsu 1.0)
            "skor_loyalitas_pelanggan",
            # kolom turunan diskon/bruto — curigai leakage, drop untuk aman
            "rasio_efektivitas_diskon",
            # hasil SETELAH transaksi — churn dirumuskan deterministik dari
            # ketiganya, dan semuanya baru diketahui pasca-pengiriman
            "rating_produk",
            "status_repeat_order",
            "status_keterlambatan_pengiriman",
            "durasi_pengiriman_hari",
        ]
    )

    print("3/7 Mengolah fitur tanggal transaksi")
    timestamp = pd.to_datetime(df["timestamp_transaksi"])
    df["tahun_transaksi"] = timestamp.dt.year
    df["bulan_transaksi"] = timestamp.dt.month
    df["hari_transaksi"] = timestamp.dt.day
    df = df.drop(columns=["timestamp_transaksi"])

    print("4/7 Memisahkan fitur dan target")
    target = "kategori_risiko_churn"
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
        stratify=y,
    )

    print("5/7 Membuat pipeline dan melatih model")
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
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    print("6/7 Mengevaluasi model")
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
    }
    print("Classification report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"Metrik: {metrics}")

    print("7/7 Menyimpan model dan hasil evaluasi")
    joblib.dump(model, models_dir / "churn_clf.joblib")
    with (models_dir / "churn_classes.json").open("w", encoding="utf-8") as file:
        json.dump(
            list(model.named_steps["clf"].classes_),
            file,
            ensure_ascii=False,
            indent=2,
        )
    with (models_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(f"Model dan metrik tersimpan di {models_dir}")


if __name__ == "__main__":
    main()
