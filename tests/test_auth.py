"""Test endpoint auth — register form lengkap, login, proteksi endpoint."""
from fastapi.testclient import TestClient

import auth
from main import app

client = TestClient(app)

EMAIL = "authuser@gmail.com"
PASSWORD = "rahasia123"


def _payload(**overrides):
    data = {
        "nama_lengkap": "Auth User",
        "nama_toko": "Toko Auth",
        "kategori_produk": "Kuliner",
        "provinsi_asal": "Jawa Tengah",
        "email": EMAIL,
        "password": PASSWORD,
        "setuju": True,
    }
    data.update(overrides)
    return data


def _register(**overrides):
    return client.post("/api/auth/register", json=_payload(**overrides))


def _login(username=EMAIL, password=PASSWORD):
    return client.post(
        "/api/auth/login", json={"username": username, "password": password}
    )


def test_register_dan_login():
    _register()  # abaikan kalau sudah terdaftar dari run sebelumnya
    r = _login()
    assert r.status_code == 200
    assert r.json()["token_type"] == "bearer"
    assert r.json()["access_token"]


def test_register_email_duplikat():
    _register()
    r = _register()
    assert r.status_code == 409


def test_register_hanya_menerima_gmail():
    users = auth._load_users()
    users.pop("user@gmail.com", None)
    users.pop("uppercase@gmail.com", None)
    auth._save_users(users)

    assert _register(email="user@gmail.com", nama_lengkap="Gmail User").status_code == 200
    assert _register(
        email="uppercase@GMAIL.COM", nama_lengkap="Uppercase Gmail User"
    ).status_code == 200
    assert _register(email="user@yahoo.com").status_code == 422
    assert _register(email="user@gmail").status_code == 422
    assert _register(email="08123456789").status_code == 422


def test_login_password_salah():
    _register()
    r = _login(password="salahbanget")
    assert r.status_code == 401


def test_register_validasi():
    assert _register(email="bukan-email").status_code == 422
    assert _register(password="1234567").status_code == 422  # < 8 karakter
    assert _register(setuju=False).status_code == 422
    assert _register(nama_lengkap="ab").status_code == 422


def test_endpoint_dilindungi_tanpa_token():
    anon = TestClient(app)
    r = anon.get("/api/stats/summary")
    assert r.status_code == 401


def test_endpoint_dengan_token():
    _register()
    token = _login().json()["access_token"]
    r = client.get(
        "/api/stats/summary",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 200


def test_me_mengembalikan_profil():
    _register()
    token = _login().json()["access_token"]
    r = client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code == 200
    assert r.json()["username"] == EMAIL
    assert r.json()["profil"]["nama_toko"] == "Toko Auth"


def test_health_tetap_publik():
    anon = TestClient(app)
    r = anon.get("/api/health")
    assert r.status_code == 200
