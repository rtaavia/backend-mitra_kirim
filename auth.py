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

JWT_SECRET = os.getenv(
    "JWT_SECRET", "dev-secret-ganti-di-produksi-minimal-32-bytes"
)
JWT_ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "10080"))  # 7 hari

PBKDF2_ITERATIONS = 200_000
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_]{3,30}$")


# ---------- Penyimpanan user ----------


def _load_users() -> dict:
    if not USERS_FILE.exists():
        return {}
    return json.loads(USERS_FILE.read_text(encoding="utf-8"))


def _save_users(users: dict) -> None:
    USERS_FILE.write_text(
        json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8"
    )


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


# ---------- Dependency & endpoint ----------


class RegisterRequest(BaseModel):
    username: str
    password: str


class LoginRequest(BaseModel):
    username: str
    password: str


bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    """Dependency FastAPI — ambil username dari header Authorization."""
    if creds is None:
        raise HTTPException(status_code=401, detail="Token tidak ditemukan")
    return decode_token(creds.credentials)


@router.post("/register")
def register(req: RegisterRequest):
    username = req.username.strip()
    if not USERNAME_RE.match(username):
        raise HTTPException(
            status_code=422,
            detail="Username harus 3-30 karakter, huruf/angka/underscore saja",
        )
    if len(req.password) < 6:
        raise HTTPException(
            status_code=422, detail="Password minimal 6 karakter"
        )

    users = _load_users()
    if username in users:
        raise HTTPException(status_code=409, detail="Username sudah dipakai")

    salt = secrets.token_hex(16)
    users[username] = {"salt": salt, "hash": _hash_password(req.password, salt)}
    _save_users(users)
    return {"pesan": "Registrasi berhasil", "username": username}


@router.post("/login")
def login(req: RegisterRequest):
    user = _load_users().get(req.username.strip())
    if not user or not _verify_password(
        req.password, user["salt"], user["hash"]
    ):
        raise HTTPException(status_code=401, detail="Username atau password salah")
    return {
        "access_token": create_token(req.username.strip()),
        "token_type": "bearer",
    }


@router.get("/me")
def me(username: str = Depends(get_current_user)):
    return {"username": username}
