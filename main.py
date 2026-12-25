"""Mitra Kirim Backend — REST API di atas dataset CSV transaksi UMKM."""
from fastapi import Depends, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from auth import get_current_user, router as auth_router
from dataset import apply_filters, load_data, provinsi_pairs
from chat import router as chat_router
from predict import router as predict_router

app = FastAPI(title="Mitra Kirim API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # longgarkan untuk development; batasi saat deploy
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
# Semua endpoint chat butuh token — muncul sebagai gembok di Swagger UI
app.include_router(chat_router, dependencies=[Depends(get_current_user)])
app.include_router(predict_router)


@app.get("/api/health")
def health():
    return {"status": "ok", "rows": len(load_data())}


@app.get("/api/meta/filters", dependencies=[Depends(get_current_user)])
def filter_options():
    """Daftar nilai unik untuk dropdown filter di Flutter."""
    df = load_data()
    cols = {
        "kategori": "kategori_produk",
        "platform": "platform_ecommerce",
        "provinsi_penjual": "provinsi_penjual",
        "provinsi_pembeli": "provinsi_pembeli",
        "zona": "wilayah_pengiriman",
        "kurir": "layanan_ekspedisi",
        "metode_bayar": "metode_pembayaran",
        "status_lambat": "status_keterlambatan_pengiriman",
    }
    return {key: sorted(df[col].dropna().unique().tolist()) for key, col in cols.items()}


@app.get("/api/meta/provinsi-asal", dependencies=[Depends(get_current_user)])
def provinsi_asal_options():
    """Daftar provinsi asal (penjual) yang tersedia di dataset."""
    df = load_data()
    return {
        "provinsi_asal": sorted(
            df["provinsi_penjual"].dropna().unique().tolist()
        )
    }


@app.get("/api/meta/provinsi-tujuan", dependencies=[Depends(get_current_user)])
def provinsi_tujuan_options(
    asal: str = Query(..., description="Provinsi penjual"),
):
    """Daftar provinsi tujuan yang punya data rute untuk provinsi asal tsb.

    Hanya mengembalikan pasangan (asal → tujuan) yang benar-benar ada di
    dataset, jadi pilihan user dijamin menghasilkan data di /api/routes/stats.
    """
    pairs = provinsi_pairs()
    tujuan = pairs.get(asal, [])

    # Jumlah transaksi per tujuan — opsional, untuk info kelengkapan data
    sub = load_data()
    sub = sub[sub["provinsi_penjual"] == asal]
    route_counts = sub.groupby("provinsi_pembeli").size().to_dict()
    return {
        "asal": asal,
        "tersedia": asal in pairs,
        "provinsi_tujuan": tujuan,
        "jumlah_transaksi_per_tujuan": {
            t: int(route_counts.get(t, 0)) for t in tujuan
        },
    }


@app.get("/api/meta/data-coverage")
def data_coverage(
    kategori: str = Query(..., description="Kategori produk"),
    provinsi: str = Query(..., description="Provinsi penjual"),
):
    """Cek ketersediaan data transaksi untuk kombinasi kategori+provinsi.

    Publik (tanpa auth) karena dipakai saat register sebelum user punya token.
    """
    df = load_data()
    irisan = df[
        (df["kategori_produk"] == kategori)
        & (df["provinsi_penjual"] == provinsi)
    ]
    return {
        "tersedia": bool(len(irisan) > 0),
        "total_irisan": int(len(irisan)),
        "total_kategori": int((df["kategori_produk"] == kategori).sum()),
        "total_provinsi": int((df["provinsi_penjual"] == provinsi).sum()),
    }


@app.get("/api/stats/summary", dependencies=[Depends(get_current_user)])
def summary(
    kategori: str | None = Query(default=None),
    platform: str | None = Query(default=None),
    provinsi_penjual: str | None = Query(default=None),
    provinsi_pembeli: str | None = Query(default=None),
    zona: str | None = Query(default=None),
    kurir: str | None = Query(default=None),
    metode_bayar: str | None = Query(default=None),
    status_lambat: str | None = Query(default=None),
):
    """KPI ringkas untuk tab Home, dengan filter opsional."""
    df = apply_filters(
        load_data(), kategori, platform, provinsi_penjual, provinsi_pembeli,
        zona, kurir, metode_bayar, status_lambat,
    )
    if df.empty:
        return {
            "total_transaksi": 0,
            "rata_rata_rating": 0,
            "persen_repeat_order": 0.0,
            "persen_tepat_waktu": 0.0,
            "rata_rata_ongkir": 0,
            "rata_rata_durasi_hari": 0.0,
        }
    return {
        "total_transaksi": int(len(df)),
        "rata_rata_rating": round(float(df["rating_produk"].mean()), 2),
        "persen_repeat_order": round(
            float((df["status_repeat_order"] == "Ya").mean() * 100), 1
        ),
        "persen_tepat_waktu": round(
            float((df["status_keterlambatan_pengiriman"] == "Tepat Waktu").mean() * 100), 1
        ),
        "rata_rata_ongkir": int(df["ongkos_kirim_riil_idr"].mean()),
        "rata_rata_durasi_hari": round(float(df["durasi_pengiriman_hari"].mean()), 1),
    }


@app.get("/api/stats/charts", dependencies=[Depends(get_current_user)])
def charts(
    kategori: str | None = Query(default=None),
    platform: str | None = Query(default=None),
    provinsi_penjual: str | None = Query(default=None),
    provinsi_pembeli: str | None = Query(default=None),
    zona: str | None = Query(default=None),
    kurir: str | None = Query(default=None),
    metode_bayar: str | None = Query(default=None),
    status_lambat: str | None = Query(default=None),
):
    """Data agregat untuk chart di tab Explore."""
    df = apply_filters(
        load_data(), kategori, platform, provinsi_penjual, provinsi_pembeli,
        zona, kurir, metode_bayar, status_lambat,
    )
    if df.empty:
        return {"total": 0}

    def dist(col):
        return df[col].value_counts().reset_index().values.tolist()

    return {
        "total": int(len(df)),
        "per_kategori": dist("kategori_produk"),
        "per_platform": dist("platform_ecommerce"),
        "per_kurir": dist("layanan_ekspedisi"),
        "per_status_lambat": dist("status_keterlambatan_pengiriman"),
        "per_risiko_churn": dist("kategori_risiko_churn"),
        "scatter_durasi_rating": df[["durasi_pengiriman_hari", "rating_produk"]]
        .values.tolist(),
    }


@app.get("/api/routes/stats", dependencies=[Depends(get_current_user)])
def route_stats(
    asal: str = Query(..., description="Provinsi penjual"),
    tujuan: str = Query(..., description="Provinsi pembeli"),
):
    """Statistik historis rute asal→tujuan untuk Kalkulator Ongkir."""
    route = apply_filters(load_data(), provinsi_penjual=asal, provinsi_pembeli=tujuan)
    if route.empty:
        # fallback: bandingkan zona/regional kalau rute spesifik tidak ada
        return {
            "ditemukan": False,
            "pesan": "Tidak ada data historis untuk rute ini",
        }

    churn_counts = route["kategori_risiko_churn"].value_counts().to_dict()

    # Statistik per kurir — "terbaik" = rating tinggi + tepat waktu + ongkir murah
    kurir_stats = (
        route.groupby("layanan_ekspedisi")
        .agg(
            jumlah_transaksi=("rating_produk", "size"),
            rata_rata_rating=("rating_produk", "mean"),
            persen_tepat_waktu=(
                "status_keterlambatan_pengiriman",
                lambda s: float((s == "Tepat Waktu").mean() * 100),
            ),
            rata_rata_ongkir=("ongkos_kirim_riil_idr", "mean"),
            rata_rata_durasi_hari=("durasi_pengiriman_hari", "mean"),
        )
        .reset_index()
    )
    for col in [
        "rata_rata_rating",
        "persen_tepat_waktu",
        "rata_rata_ongkir",
        "rata_rata_durasi_hari",
    ]:
        kurir_stats[col] = kurir_stats[col].round(2)
    kurir_stats = kurir_stats.sort_values(
        ["rata_rata_rating", "persen_tepat_waktu", "rata_rata_ongkir"],
        ascending=[False, False, True],
    )
    kurir_terbaik = (
        kurir_stats.iloc[0]["layanan_ekspedisi"] if len(kurir_stats) else None
    )

    return {
        "ditemukan": True,
        "jumlah_transaksi": int(len(route)),
        "estimasi_ongkir": int(route["ongkos_kirim_riil_idr"].median()),
        "rata_rata_ongkir": int(route["ongkos_kirim_riil_idr"].mean()),
        "estimasi_durasi_hari": float(route["durasi_pengiriman_hari"].median()),
        "rata_rata_rating": round(float(route["rating_produk"].mean()), 2),
        "persen_tepat_waktu": round(
            float((route["status_keterlambatan_pengiriman"] == "Tepat Waktu").mean() * 100), 1
        ),
        "persen_repeat_order": round(
            float((route["status_repeat_order"] == "Ya").mean() * 100), 1
        ),
        "distribusi_risiko_churn": churn_counts,
        "kurir_terbaik": kurir_terbaik,
        "per_kurir": kurir_stats.to_dict(orient="records"),
        "rute": f"{asal} → {tujuan}",
    }


@app.get("/api/reviews", dependencies=[Depends(get_current_user)])
def reviews(
    kategori: str | None = Query(default=None),
    rating_max: int | None = Query(default=None, ge=1, le=5),
    status_repeat: str | None = Query(default=None),
    limit: int = Query(default=50, le=200),
):
    """Ulasan asli konsumen untuk Explorer Ulasan."""
    df = apply_filters(load_data(), kategori=kategori)
    if rating_max:
        df = df[df["rating_produk"] <= rating_max]
    if status_repeat:
        df = df[df["status_repeat_order"] == status_repeat]

    cols = [
        "transaksi_id", "kategori_produk", "platform_ecommerce",
        "provinsi_penjual", "provinsi_pembeli", "rating_produk",
        "status_repeat_order", "teks_ulasan_konsumen",
        "kategori_risiko_churn", "durasi_pengiriman_hari",
        "status_keterlambatan_pengiriman",
    ]
    return df[cols].head(limit).to_dict(orient="records")


@app.get("/api/transactions", dependencies=[Depends(get_current_user)])
def transactions(
    kategori: str | None = Query(default=None),
    platform: str | None = Query(default=None),
    provinsi_penjual: str | None = Query(default=None),
    provinsi_pembeli: str | None = Query(default=None),
    zona: str | None = Query(default=None),
    kurir: str | None = Query(default=None),
    metode_bayar: str | None = Query(default=None),
    status_lambat: str | None = Query(default=None),
    limit: int = Query(default=100, le=500),
    offset: int = Query(default=0, ge=0),
):
    """List transaksi dengan filter + paginasi untuk drill-down."""
    df = apply_filters(
        load_data(), kategori, platform, provinsi_penjual, provinsi_pembeli,
        zona, kurir, metode_bayar, status_lambat,
    )
    drop = ["teks_ulasan_konsumen", "penalaran_konsumen_cot"]
    page = df.drop(columns=[c for c in drop if c in df.columns])
    page = page.iloc[offset : offset + limit]
    return {
        "total": int(len(df)),
        "limit": limit,
        "offset": offset,
        "data": page.to_dict(orient="records"),
    }
