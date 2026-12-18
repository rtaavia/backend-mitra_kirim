"""Test otomatis untuk Mitra Kirim API — jalankan: pytest -v"""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

# Daftarkan user test (abaikan 409 kalau sudah ada) lalu ambil token
_register_payload = {
    "nama_lengkap": "User Test",
    "nama_toko": "Toko Test",
    "kategori_produk": "Kuliner",
    "provinsi_asal": "Jawa Tengah",
    "email": "test@example.com",
    "password": "test1234",
    "setuju": True,
}
client.post("/api/auth/register", json=_register_payload)
_resp = client.post(
    "/api/auth/login",
    json={"username": "test@example.com", "password": "test1234"},
)
client.headers["Authorization"] = f"Bearer {_resp.json()['access_token']}"


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["rows"] == 1000


def test_summary():
    r = client.get("/api/stats/summary")
    assert r.status_code == 200
    data = r.json()
    assert data["total_transaksi"] == 1000
    assert 1 <= data["rata_rata_rating"] <= 5
    assert 0 <= data["persen_tepat_waktu"] <= 100


def test_filter_options():
    r = client.get("/api/meta/filters")
    assert r.status_code == 200
    data = r.json()
    assert "Kuliner & Makanan Ringan Khas" in data["kategori"]
    assert "Jawa Tengah" in data["provinsi_penjual"]


def test_route_stats_ditemukan():
    r = client.get(
        "/api/routes/stats",
        params={"asal": "Jawa Tengah", "tujuan": "Maluku Utara"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["ditemukan"] is True
    assert data["jumlah_transaksi"] >= 1
    assert data["estimasi_ongkir"] > 0


def test_route_stats_tidak_ditemukan():
    r = client.get(
        "/api/routes/stats",
        params={"asal": "Provinsi Palsu", "tujuan": "Nirwana"},
    )
    assert r.status_code == 200
    assert r.json()["ditemukan"] is False


def test_charts_dengan_filter():
    r = client.get("/api/stats/charts", params={"zona": "Wilayah Tertinggal / 3T"})
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 137
    assert len(data["per_kategori"]) > 0


def test_transactions_paginasi():
    r = client.get("/api/transactions", params={"limit": 10, "offset": 0})
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 1000
    assert len(data["data"]) == 10

    r2 = client.get("/api/transactions", params={"limit": 10, "offset": 10})
    assert r2.json()["data"][0]["transaksi_id"] != data["data"][0]["transaksi_id"]


def test_reviews_filter_rating():
    r = client.get("/api/reviews", params={"rating_max": 2, "limit": 50})
    assert r.status_code == 200
    for row in r.json():
        assert row["rating_produk"] <= 2
        assert "teks_ulasan_konsumen" in row


def test_validasi_parameter():
    # rating_max di luar range 1-5 harus ditolak
    r = client.get("/api/reviews", params={"rating_max": 9})
    assert r.status_code == 422
