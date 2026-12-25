"""Loading & filtering dataset CSV — dipakai bersama oleh main.py dan chat.py."""
from functools import lru_cache
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "transaksi.csv"


@lru_cache(maxsize=1)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


@lru_cache(maxsize=1)
def provinsi_pairs() -> dict[str, list[str]]:
    """Peta provinsi_penjual → daftar provinsi_pembeli yang punya data rute.

    Dipakai Kalkulator Ongkir supaya dropdown provinsi tujuan hanya menampilkan
    rute yang benar-benar ada di dataset (hasil tidak akan kosong).
    """
    df = load_data()
    pairs = (
        df[["provinsi_penjual", "provinsi_pembeli"]]
        .dropna()
        .drop_duplicates()
    )
    return {
        asal: sorted(grp["provinsi_pembeli"].unique().tolist())
        for asal, grp in pairs.groupby("provinsi_penjual")
    }


def apply_filters(
    df: pd.DataFrame,
    kategori: str | None = None,
    platform: str | None = None,
    provinsi_penjual: str | None = None,
    provinsi_pembeli: str | None = None,
    zona: str | None = None,
    kurir: str | None = None,
    metode_bayar: str | None = None,
    status_lambat: str | None = None,
) -> pd.DataFrame:
    if kategori:
        df = df[df["kategori_produk"] == kategori]
    if platform:
        df = df[df["platform_ecommerce"] == platform]
    if provinsi_penjual:
        df = df[df["provinsi_penjual"] == provinsi_penjual]
    if provinsi_pembeli:
        df = df[df["provinsi_pembeli"] == provinsi_pembeli]
    if zona:
        df = df[df["wilayah_pengiriman"] == zona]
    if kurir:
        df = df[df["layanan_ekspedisi"] == kurir]
    if metode_bayar:
        df = df[df["metode_pembayaran"] == metode_bayar]
    if status_lambat:
        df = df[df["status_keterlambatan_pengiriman"] == status_lambat]
    return df
