"""Autentikasi Mitra Kirim — register/login JWT + proteksi endpoint.

User disimpan di data/users.json (password di-hash PBKDF2, bukan plaintext).
File itu di-gitignore supaya hash password tidak ikut ke-commit.
"""
import hashlib
import json
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

load_dotenv()

router = APIRouter(prefix="/api/auth", tags=["auth"])

BASE_DIR = Path(__file__).resolve().parent
USERS_FILE = BASE_DIR / "data" / "users.json"
OTP_FILE = BASE_DIR / "data" / "otp.json"

OTP_EXPIRE_MINUTES = 10
OTP_MAX_ATTEMPTS = 3

JWT_SECRET = os.getenv(
    "JWT_SECRET", "dev-secret-ganti-di-produksi-minimal-32-bytes"
)
JWT_ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "10080"))  # 7 hari

PBKDF2_ITERATIONS = 200_000


# ---------- Penyimpanan user ----------


def _load_users() -> dict:
    if not USERS_FILE.exists():
        return {}
    return json.loads(USERS_FILE.read_text(encoding="utf-8"))


def _save_users(users: dict) -> None:
    USERS_FILE.write_text(
        json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------- Penyimpanan OTP ----------


def _load_otps() -> dict:
    if not OTP_FILE.exists():
        return {}
    return json.loads(OTP_FILE.read_text(encoding="utf-8"))


def _save_otps(otps: dict) -> None:
    OTP_FILE.write_text(
        json.dumps(otps, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _generate_otp() -> str:
    """Generate kode OTP 6 digit acak pakai secrets (cryptographically safe)."""
    return str(secrets.randbelow(900000) + 100000)


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ITERATIONS
    ).hex()


def _verify_password(password: str, salt: str, hashed: str) -> bool:
    return secrets.compare_digest(_hash_password(password, salt), hashed)


# ---------- JWT ----------


def create_token(username: str) -> str:
    payload = {
        "sub": username,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=TOKEN_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> str:
    """Return username dari token, raise 401 kalau invalid/expired."""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        username = payload.get("sub")
        if not username:
            raise HTTPException(status_code=401, detail="Token tidak valid")
        return username
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token kedaluwarsa, login ulang")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Token tidak valid")


def load_user_profil(username: str) -> dict | None:
    """Ambil profil toko user dari users.json (dict kosong kalau user tidak ada)."""
    users = _load_users()
    user = users.get(username)
    if not user:
        return None
    return user.get("profil", {})


# ---------- Dependency & endpoint ----------


class RegisterRequest(BaseModel):
    """Formulir pendaftaran Mitra Kirim (layar Daftar)."""

    nama_lengkap: str
    nama_toko: str
    kategori_produk: str
    provinsi_asal: str
    email: str  # alamat email Gmail
    password: str  # minimal 8 karakter
    setuju: bool = False  # centang Syarat & Ketentuan + Kebijakan Privasi


class LoginRequest(BaseModel):
    username: str  # alamat email Gmail yang dipakai saat daftar
    password: str


class ForgotPasswordRequest(BaseModel):
    """Formulir lupa kata sandi — hanya email."""

    email: str


class ResetPasswordRequest(BaseModel):
    """Formulir ganti kata sandi dengan verifikasi OTP."""

    email: str
    otp: str
    password_baru: str


bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    """Dependency FastAPI — ambil username dari header Authorization."""
    if creds is None:
        raise HTTPException(status_code=401, detail="Token tidak ditemukan")
    return decode_token(creds.credentials)


def _validasi_register(req: RegisterRequest) -> str:
    """Validasi field formulir. Return alamat email Gmail lowercase."""
    if len(req.nama_lengkap.strip()) < 3:
        raise HTTPException(status_code=422, detail="Nama lengkap minimal 3 karakter")
    if len(req.nama_toko.strip()) < 3:
        raise HTTPException(status_code=422, detail="Nama toko minimal 3 karakter")
    if not req.kategori_produk.strip():
        raise HTTPException(status_code=422, detail="Kategori produk wajib diisi")
    if not req.provinsi_asal.strip():
        raise HTTPException(status_code=422, detail="Provinsi asal toko wajib diisi")

    identitas = req.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@gmail\.com", identitas):
        raise HTTPException(
            status_code=422,
            detail="Masukkan email Gmail yang valid (@gmail.com)",
        )

    if len(req.password) < 8:
        raise HTTPException(status_code=422, detail="Password minimal 8 karakter")
    if not req.setuju:
        raise HTTPException(
            status_code=422,
            detail="Anda harus menyetujui Syarat & Ketentuan dan Kebijakan Privasi",
        )
    return identitas


@router.post("/register")
def register(req: RegisterRequest):
    identitas = _validasi_register(req)

    users = _load_users()
    if identitas in users:
        raise HTTPException(status_code=409, detail="Email sudah terdaftar")

    salt = secrets.token_hex(16)
    users[identitas] = {
        "salt": salt,
        "hash": _hash_password(req.password, salt),
        "profil": {
            "nama_lengkap": req.nama_lengkap.strip(),
            "nama_toko": req.nama_toko.strip(),
            "kategori_produk": req.kategori_produk.strip(),
            "provinsi_asal": req.provinsi_asal.strip(),
            "email": identitas,
        },
    }
    _save_users(users)
    return {"pesan": "Registrasi berhasil", "username": identitas}


@router.post("/login")
def login(req: LoginRequest):
    user = _load_users().get(req.username.strip().lower())
    if not user or not _verify_password(
        req.password, user["salt"], user["hash"]
    ):
        raise HTTPException(status_code=401, detail="Email atau password salah")
    return {
        "access_token": create_token(req.username.strip().lower()),
        "token_type": "bearer",
    }


@router.get("/me")
def me(username: str = Depends(get_current_user)):
    profil = _load_users().get(username, {}).get("profil", {})
    return {"username": username, "profil": profil}


@router.post("/forgot-password")
def forgot_password(req: ForgotPasswordRequest):
    """Minta kode OTP untuk lupa kata sandi.

    Kode OTP dikembalikan dalam response sengaja untuk demo (frontend menampilkan
    kode di layar setelah loading). OTP disimpan sebagai hash di otp.json.
    """
    email = req.email.strip().lower()
    users = _load_users()
    if email not in users:
        raise HTTPException(status_code=404, detail="Email tidak terdaftar")

    otps = _load_otps()
    salt = secrets.token_hex(16)
    otp = _generate_otp()
    expires_at = (
        datetime.now(timezone.utc) + timedelta(minutes=OTP_EXPIRE_MINUTES)
    ).isoformat()
    otps[email] = {
        "salt": salt,
        "otp_hash": _hash_password(otp, salt),
        "expires_at": expires_at,
        "attempts": 0,
    }
    _save_otps(otps)
    return {"pesan": "Kode OTP dibuat", "otp": otp}


@router.post("/reset-password")
def reset_password(req: ResetPasswordRequest):
    """Ganti kata sandi dengan verifikasi OTP (urutan validasi ketat)."""
    if len(req.password_baru) < 8:
        raise HTTPException(status_code=422, detail="Password minimal 8 karakter")

    email = req.email.strip().lower()
    otps = _load_otps()
    entry = otps.get(email)
    if not entry:
        raise HTTPException(
            status_code=400,
            detail="Minta kode OTP baru melalui forgot-password",
        )

    expires_at = datetime.fromisoformat(entry["expires_at"])
    if expires_at < datetime.now(timezone.utc):
        del otps[email]
        _save_otps(otps)
        raise HTTPException(
            status_code=410,
            detail="Kode OTP kedaluwarsa, minta kode baru",
        )

    if entry["attempts"] >= OTP_MAX_ATTEMPTS:
        del otps[email]
        _save_otps(otps)
        raise HTTPException(
            status_code=429,
            detail="Terlalu banyak percobaan salah, minta kode baru",
        )

    if not _verify_password(req.otp, entry["salt"], entry["otp_hash"]):
        entry["attempts"] += 1
        _save_otps(otps)
        raise HTTPException(status_code=400, detail="Kode OTP salah")

    # Sukses: ganti password dan hapus OTP (one-time use)
    users = _load_users()
    new_salt = secrets.token_hex(16)
    users[email]["salt"] = new_salt
    users[email]["hash"] = _hash_password(req.password_baru, new_salt)
    _save_users(users)

    del otps[email]
    _save_otps(otps)
    return {"pesan": "Kata sandi berhasil diubah"}
