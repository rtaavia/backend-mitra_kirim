"""Asisten AI Mitra Kirim — intent matching lokal + opsional LLM Gemini.

Alur:
1. Parse pertanyaan → deteksi provinsi/kategori/keyword yang disebut
2. Kumpulkan statistik relevan dari dataset (konteks)
3. Kalau GEMINI_API_KEY ada → kirim konteks + pertanyaan ke Gemini
4. Kalau tidak ada / Gemini error → fallback jawaban template lokal
"""
import os
import re

import httpx
from dotenv import load_dotenv
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from dataset import apply_filters, load_data
from auth import get_current_user, load_user_profil

load_dotenv()

router = APIRouter(prefix="/api", tags=["chat"])

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Model cadangan kalau model utama kena 503/429 — coba berurutan
GEMINI_MODELS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_MODELS",
        f"{GEMINI_MODEL},gemini-3.5-flash,gemini-flash-latest,gemini-3.1-flash-lite",
    ).split(",")
    if m.strip()
]
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Kata kunci topik — kalau nggak ada satupun di pertanyaan, dianggap di luar topik
TOPIK_KEYWORDS = [
    "ongkir", "kirim", "pengiriman", "transaksi", "umkm", "produk",
    "kategori", "kurir", "rating", "ulasan", "pelanggan", "pembeli",
    "penjual", "marketplace", "e-commerce", "ecommerce", "belanja",
    "toko", "churn", "loyal", "subsidi", "voucher", "diskon", "mitra kirim",
    "batik", "kuliner", "fashion", "kriya", "kopi", "souvenir", "kerajinan",
]


class ChatRequest(BaseModel):
    pertanyaan: str
    mode: str | None = None  # "data" | "ulasan" | "strategi" (opsional)


# ---------- Intent matching & konteks ----------


def _find_mentions(text: str, options: list[str]) -> list[str]:
    """Cari nilai dari daftar options yang disebut di teks.

    Mengembalikan match diurutkan berdasarkan posisi kemunculan di teks,
    dan membuang match yang substring dari match lain yang lebih panjang
    (misal "Maluku" dibuang kalau "Maluku Utara" juga match).
    """
    low = text.lower()
    found = []  # (posisi_mulai, nilai)
    for opt in options:
        pos = low.find(opt.lower())
        if pos != -1:
            found.append((pos, opt))
    # buang yang substring dari match lain
    values = [v for _, v in found]
    kept = [
        v for v in values
        if not any(v != w and v.lower() in w.lower() for w in values)
    ]
    # urutkan berdasarkan posisi kemunculan di teks
    pos_map = {v: p for p, v in found}
    kept.sort(key=lambda v: pos_map[v])
    return kept


# Nama panggilan umum → nama resmi di dataset
# (user ngetik "jakarta", dataset pakai "DKI Jakarta", dst)
# Termasuk slang/singkatan kategori agar "_find_mentions" tidakandalkan exact match nama resmi.
ALIAS = {
    # Provinsi
    "jakarta": "DKI Jakarta",
    "dki": "DKI Jakarta",
    "jkt": "DKI Jakarta",
    "jogja": "DI Yogyakarta",
    "yogyakarta": "DI Yogyakarta",
    "yogya": "DI Yogyakarta",
    "diy": "DI Yogyakarta",
    "solo": "Jawa Tengah",
    "semarang": "Jawa Tengah",
    "jateng": "Jawa Tengah",
    "surabaya": "Jawa Timur",
    "sby": "Jawa Timur",
    "jatim": "Jawa Timur",
    "bandung": "Jawa Barat",
    "bdg": "Jawa Barat",
    "jabar": "Jawa Barat",
    "medan": "Sumatera Utara",
    "sumut": "Sumatera Utara",
    "palembang": "Sumatera Selatan",
    "sumsel": "Sumatera Selatan",
    "padang": "Sumatera Barat",
    "sumbar": "Sumatera Barat",
    "lampung": "Lampung",
    "aceh": "Aceh",
    "jambi": "Jambi",
    "bengkulu": "Bengkulu",
    "riau": "Riau",
    "banten": "Banten",
    "batam": "Kepulauan Riau",
    "tanjung pinang": "Kepulauan Riau",
    "kepri": "Kepulauan Riau",
    "pangkal pinang": "Kep. Bangka Belitung",
    "babel": "Kep. Bangka Belitung",
    "pontianak": "Kalimantan Barat",
    "kalbar": "Kalimantan Barat",
    "banjarmasin": "Kalimantan Selatan",
    "kalsel": "Kalimantan Selatan",
    "palangkaraya": "Kalimantan Tengah",
    "kalteng": "Kalimantan Tengah",
    "balikpapan": "Kalimantan Timur",
    "kaltim": "Kalimantan Timur",
    "tarakan": "Kalimantan Utara",
    "kalut": "Kalimantan Utara",
    "makassar": "Sulawesi Selatan",
    "sulsel": "Sulawesi Selatan",
    "manado": "Sulawesi Utara",
    "sulut": "Sulawesi Utara",
    "palu": "Sulawesi Tengah",
    "sulteng": "Sulawesi Tengah",
    "kendari": "Sulawesi Tenggara",
    "sultra": "Sulawesi Tenggara",
    "mamuju": "Sulawesi Barat",
    "sulbar": "Sulawesi Barat",
    "gorontalo": "Gorontalo",
    "ambon": "Maluku",
    "maluku": "Maluku",
    "ternate": "Maluku Utara",
    "malut": "Maluku Utara",
    "denpasar": "Bali",
    "bali": "Bali",
    "kupang": "Nusa Tenggara Timur",
    "ntt": "Nusa Tenggara Timur",
    "mataram": "Nusa Tenggara Barat",
    "ntb": "Nusa Tenggara Barat",
    "jayapura": "Papua",
    "papua": "Papua",
    # Kategori (slang/singkatan → nilai resmi CSV)
    "batik": "Fashion Muslim & Batik",
    "fashion": "Fashion Muslim & Batik",
    "kuliner": "Kuliner & Makanan Ringan Khas",
    "makanan": "Kuliner & Makanan Ringan Khas",
    "kopi": "Kopi & Minuman Olahan",
    "minuman": "Kopi & Minuman Olahan",
    "aksesoris": "Aksesoris & Souvenir Daerah",
    "souvenir": "Aksesoris & Souvenir Daerah",
    "kerajinan": "Kriya & Kerajinan Tangan",
    "kriya": "Kriya & Kerajinan Tangan",
    "kecantikan": "Kecantikan & Herbal Lokal",
    "herbal": "Kecantikan & Herbal Lokal",
    "peralatan rumah tangga": "Peralatan Rumah Tangga Lokal",
    "dapur": "Peralatan Rumah Tangga Lokal",
}


def _canonical_text(text: str) -> str:
    """Ganti alias nama tempat/kategori dengan nama resmi dataset (word-boundary, satu lewat).

    Semua alias dicocokkan dalam satu pass dengan alternasi (kunci panjang dulu) supaya
    hasil pengganti tidak dicocokkan ulang oleh alias lain yang lebih pendek.
    """
    if not ALIAS:
        return text
    keys = sorted(ALIAS, key=len, reverse=True)
    pattern = r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b"

    def repl(m: re.Match) -> str:
        return ALIAS[m.group(0).lower()]

    return re.sub(pattern, repl, text, flags=re.IGNORECASE)


def build_context(
    pertanyaan: str,
    mode: str | None = None,
    profil: dict | None = None,
) -> dict:
    """Kumpulkan statistik relevan berdasarkan entitas di pertanyaan.

    `mode` ("data" | "ulasan" | "strategi") mengarahkan bagian konteks yang difokuskan;
    `profil` adalah profil toko user yang login (dari users.json) dan disuntik ke konteks
    agar jawaban dapat disesuaikan dengan toko milik user.
    """
    df = load_data()
    q = pertanyaan.lower()
    teks = _canonical_text(pertanyaan)
    ctx: dict = {}

    # Profil user yang login — selalu disertakan kalau ada
    if profil:
        ctx["profil"] = profil

    ctx["_mode"] = mode

    provinsi = sorted(set(df["provinsi_penjual"].unique()) | set(df["provinsi_pembeli"].unique()))
    kategori = sorted(df["kategori_produk"].unique().tolist())
    kurir = sorted(df["layanan_ekspedisi"].unique().tolist())
    zona = sorted(df["wilayah_pengiriman"].unique().tolist())

    provinsi_disebut = _find_mentions(teks, provinsi)
    kat = _find_mentions(teks, kategori)
    kur = _find_mentions(teks, kurir)
    zon = _find_mentions(teks, zona)

    # Ringkasan umum selalu disertakan
    ctx["ringkasan"] = {
        "total_transaksi": int(len(df)),
        "rata_rata_rating": round(float(df["rating_produk"].mean()), 2),
        "rata_rata_ongkir": int(df["ongkos_kirim_riil_idr"].mean()),
        "rata_rata_durasi_hari": round(float(df["durasi_pengiriman_hari"].mean()), 1),
        "distribusi_risiko_churn": df["kategori_risiko_churn"]
        .value_counts()
        .to_dict(),
        "top_kategori": df["kategori_produk"]
        .value_counts()
        .head(3)
        .to_dict(),
        "top_kurir": df["layanan_ekspedisi"]
        .value_counts()
        .head(3)
        .to_dict(),
    }

    # Rute spesifik: 2 provinsi pertama yang disebut dianggap asal→tujuan
    # (urutan mengikuti posisi di kalimat, misal "dari A ke B")
    if len(provinsi_disebut) >= 2:
        asal, tujuan = provinsi_disebut[0], provinsi_disebut[1]
        route = df[
            (df["provinsi_penjual"] == asal)
            & (df["provinsi_pembeli"] == tujuan)
        ]
        if not route.empty:
            ctx["rute"] = {
                "rute": f"{asal} → {tujuan}",
                "jumlah_transaksi": int(len(route)),
                "rata_rata_ongkir": int(route["ongkos_kirim_riil_idr"].mean()),
                "rata_rata_durasi_hari": round(
                    float(route["durasi_pengiriman_hari"].mean()), 1
                ),
                "rata_rata_rating": round(float(route["rating_produk"].mean()), 2),
                "distribusi_risiko_churn": route["kategori_risiko_churn"]
                .value_counts()
                .to_dict(),
            }
    elif len(provinsi_disebut) == 1:
        # Satu provinsi disebut → statistik semua transaksi yang melibatkan provinsi itu
        p = provinsi_disebut[0]
        sub = df[
            (df["provinsi_penjual"] == p) | (df["provinsi_pembeli"] == p)
        ]
        if not sub.empty:
            ctx["provinsi"] = {
                "nama": p,
                "jumlah_transaksi": int(len(sub)),
                "rata_rata_ongkir": int(sub["ongkos_kirim_riil_idr"].mean()),
                "rata_rata_durasi_hari": round(
                    float(sub["durasi_pengiriman_hari"].mean()), 1
                ),
                "rata_rata_rating": round(float(sub["rating_produk"].mean()), 2),
                "persen_tepat_waktu": round(
                    float(
                        (sub["status_keterlambatan_pengiriman"] == "Tepat Waktu")
                        .mean()
                        * 100
                    ),
                    1,
                ),
            }

    # Filter kategori jika disebut
    if kat:
        sub = df[df["kategori_produk"] == kat[0]]
        if not sub.empty:
            ctx["kategori"] = {
                "nama": kat[0],
                "jumlah_transaksi": int(len(sub)),
                "rata_rata_rating": round(float(sub["rating_produk"].mean()), 2),
                "rata_rata_ongkir": int(sub["ongkos_kirim_riil_idr"].mean()),
            }

    # Pertanyaan soal ulasan → ambil sampel ulasan + tema keluhan
    want_ulasan = mode == "ulasan" or any(w in q for w in ["ulasan", "komplain", "keluhan", "review"])
    if want_ulasan:
        low_rating = df[df["rating_produk"] <= 3].head(5)
        ctx["sampel_ulasan_rating_rendah"] = low_rating[
            ["kategori_produk", "rating_produk", "teks_ulasan_konsumen"]
        ].to_dict(orient="records")

    # Mode strategi → konteks risiko churn & retensi untuk rekomendasi bisnis
    if mode == "strategi":
        churn_by_kat = (
            df.groupby("kategori_produk")["kategori_risiko_churn"]
            .apply(lambda s: (s == "Tinggi").mean() * 100)
            .sort_values(ascending=False)
            .head(5)
        )
        repeat_by_kat = (
            df.groupby("kategori_produk")["status_repeat_order"]
            .apply(lambda s: (s == "Ya").mean() * 100)
            .sort_values(ascending=False)
            .head(5)
        )
        ctx["strategi"] = {
            "kategori_risiko_churn_tertinggi": {
                k: round(float(v), 1) for k, v in churn_by_kat.items()
            },
            "kategori_repeat_order_tertinggi": {
                k: round(float(v), 1) for k, v in repeat_by_kat.items()
            },
            "persen_repeat_order_keseluruhan": round(
                float((df["status_repeat_order"] == "Ya").mean() * 100), 1
            ),
        }

    return ctx


def _context_to_text(ctx: dict) -> str:
    import json

    return json.dumps(ctx, ensure_ascii=False, indent=2, default=str)


# ---------- Jawaban lokal (fallback tanpa API key) ----------


def local_answer(ctx: dict, pertanyaan: str) -> str:
    ringkas = ctx.get("ringkasan", {})
    bagian = [
        f"Berdasarkan {ringkas.get('total_transaksi', 0)} transaksi historis "
        f"di dataset Mitra Kirim:",
        f"- Rata-rata rating produk: {ringkas.get('rata_rata_rating')}",
        f"- Rata-rata ongkir: Rp{ringkas.get('rata_rata_ongkir'):,}".replace(",", "."),
        f"- Rata-rata durasi kirim: {ringkas.get('rata_rata_durasi_hari')} hari",
        f"- Distribusi risiko churn: {ringkas.get('distribusi_risiko_churn')}",
    ]

    if "rute" in ctx:
        r = ctx["rute"]
        bagian.append(
            f"\nUntuk rute {r['rute']} ({r['jumlah_transaksi']} transaksi): "
            f"ongkir rata-rata Rp{r['rata_rata_ongkir']:,}".replace(",", ".")
            + f", durasi {r['rata_rata_durasi_hari']} hari, "
            f"rating {r['rata_rata_rating']}."
        )
    if "kategori" in ctx:
        k = ctx["kategori"]
        bagian.append(
            f"\nKategori {k['nama']}: {k['jumlah_transaksi']} transaksi, "
            f"rating {k['rata_rata_rating']}, ongkir rata-rata "
            f"Rp{k['rata_rata_ongkir']:,}".replace(",", ".") + "."
        )

    # Mode mengarahkan isi jawaban fallback (bukan hanya disimpan)
    mode = ctx.get("_mode")
    if mode == "ulasan" and "sampel_ulasan_rating_rendah" in ctx:
        bagian.append("\nSampel ulasan rating rendah untuk evaluasi kualitas:")
        for u in ctx["sampel_ulasan_rating_rendah"][:3]:
            bagian.append(
                f"- [{u['kategori_produk']}] rating {u['rating_produk']}: "
                f"{u['teks_ulasan_konsumen'][:80]}..."
            )
    elif mode == "strategi" and "strategi" in ctx:
        st = ctx["strategi"]
        bagian.append(
            f"\nStrategi retensi: repeat order keseluruhan {st['persen_repeat_order_keseluruhan']}%. "
            f"Kategori repeat tertinggi: {st['kategori_repeat_order_tertinggi']}. "
            f"Kategori risiko churn tertinggi: {st['kategori_risiko_churn_tertinggi']}."
        )

    bagian.append(
        "\n_(Mode offline — jawab berdasarkan statistik dataset. "
        "Tambah GEMINI_API_KEY di .env untuk jawaban AI lebih natural.)_"
    )
    return "\n".join(bagian)


# ---------- Gemini ----------

SYSTEM_PROMPT = (
    "Kamu adalah asisten Mitra Kirim, pendamping keputusan untuk penjual UMKM "
    "Indonesia. Jawab SEMUA pesan user dalam Bahasa Indonesia yang natural, "
    "santai, dan actionable — seperti orang yang ngobrol, bukan robot. "
    "Kalau user menyapa, mengobrol ringan, atau bertanya di luar topik data "
    "(cuaca, hobi, dll), tetap jawab dengan ramah dan singkat, lalu arahkan "
    "percakapan kembali ke topik Mitra Kirim secara halus. "
    "Kalau data historis relevan, kaitkan jawabannya dengan angka tersebut. "
    "Kalau pertanyaannya butuh saran umum berjualan, tetap jawab sebisanya "
    "dengan menyinggung bahwa datamu simulasi riset. "
    "Jangan mengarang angka yang tidak ada di data."
)


def call_gemini(pertanyaan: str, ctx: dict) -> str:
    import time

    prompt = (
        f"Data historis (JSON):\n{_context_to_text(ctx)}\n\n"
        f"Pertanyaan user: {pertanyaan}"
    )
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 4096},
    }

    # Coba tiap model berurutan; retry error sementara per model
    last_err = None
    for model in GEMINI_MODELS:
        url = GEMINI_URL.format(model=model)
        for attempt in range(2):
            try:
                resp = httpx.post(
                    url,
                    params={"key": GEMINI_API_KEY},
                    json=body,
                    timeout=45,
                )
                resp.raise_for_status()
                data = resp.json()
                # Gabung semua parts — model thinking bisa kirim teks di beberapa part
                parts = (
                    data["candidates"][0]["content"].get("parts", [])
                )
                teks = "".join(p.get("text", "") for p in parts).strip()
                if teks:
                    return teks
                raise ValueError("respons Gemini kosong")
            except httpx.HTTPStatusError as e:
                last_err = e
                code = e.response.status_code
                if code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(2)
                    continue
                break  # error lain / attempt terakhir → model berikutnya
            except httpx.TransportError as e:
                last_err = e
                if attempt == 0:
                    time.sleep(2)
                    continue
                break
    raise last_err


# ---------- Endpoint ----------


OFF_TOPIC_MSG = (
    "Maaf, saya Mitra Kirim hanya bisa membantu pertanyaan seputar "
    "pengiriman, transaksi, dan perilaku konsumen UMKM Indonesia. "
    "Coba tanyakan misalnya: \"berapa ongkir dari Jawa Tengah ke Papua?\" "
    "atau \"kategori apa yang paling banyak repeat order?\""
)


def is_on_topic(pertanyaan: str) -> bool:
    q = pertanyaan.lower()
    if any(k in q for k in TOPIK_KEYWORDS):
        return True
    # nama provinsi/kategori/kurir juga dianggap on-topic
    df = load_data()
    values = (
        df["provinsi_penjual"].unique().tolist()
        + df["kategori_produk"].unique().tolist()
        + df["layanan_ekspedisi"].unique().tolist()
    )
    return bool(_find_mentions(_canonical_text(pertanyaan), [str(v) for v in values]))


@router.post("/chat")
def chat(req: ChatRequest, username: str = Depends(get_current_user)):
    topik = is_on_topic(req.pertanyaan)
    profil = load_user_profil(username)
    ctx = build_context(req.pertanyaan, mode=req.mode, profil=profil)

    jawaban = None
    sumber = "lokal"
    if GEMINI_API_KEY:
        try:
            jawaban = call_gemini(req.pertanyaan, ctx)
            sumber = "gemini"
        except Exception as e:
            import logging

            logging.getLogger("mitra_kirim").warning(
                "Gemini gagal, fallback ke lokal: %s", e
            )
            jawaban = None

    if jawaban is None:
        jawaban = (
            local_answer(ctx, req.pertanyaan)
            if topik
            else OFF_TOPIC_MSG
        )

    return {
        "jawaban": jawaban,
        "sumber": sumber,
        "mode": req.mode,
        "topik": topik,
        "konteks": {
            "total_transaksi": ctx.get("ringkasan", {}).get("total_transaksi"),
            "punya_rute": "rute" in ctx,
            "punya_kategori": "kategori" in ctx,
            "punya_ulasan": "sampel_ulasan_rating_rendah" in ctx,
        },
    }
