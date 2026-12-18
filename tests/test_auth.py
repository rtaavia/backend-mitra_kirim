"""Test endpoint auth — register, login, proteksi endpoint."""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

USERNAME = "authuser"
PASSWORD = "rahasia123"


def _register(username=USERNAME, password=PASSWORD):
    return client.post(
        "/api/auth/register", json={"username": username, "password": password}
    )


def _login(username=USERNAME, password=PASSWORD):
    return client.post(
        "/api/auth/login", json={"username": username, "password": password}
    )


def test_register_dan_login():
    _register()  # abaikan kalau sudah terdaftar dari run sebelumnya
    r = _login()
    assert r.status_code == 200
    assert r.json()["token_type"] == "bearer"
    assert r.json()["access_token"]


def test_register_username_duplikat():
    _register()
    r = _register()
    assert r.status_code == 409


def test_login_password_salah():
    _register()
    r = _login(password="salahbanget")
    assert r.status_code == 401


def test_register_validasi():
    r = _register(username="ab", password="123456")  # username < 3 karakter
    assert r.status_code == 422
    r = _register(username="validname", password="123")  # password < 6
    assert r.status_code == 422


def test_endpoint_dilindungi_tanpa_token():
    # client baru tanpa header auth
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


def test_health_tetap_publik():
    anon = TestClient(app)
    r = anon.get("/api/health")
    assert r.status_code == 200
