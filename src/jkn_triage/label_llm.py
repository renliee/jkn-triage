import argparse
import csv
import json
import logging
import os
import re
import time
from datetime import UTC, datetime

import pandas as pd

from .config import ROOT, categories, load_config, path

log = logging.getLogger(__name__)

SYSTEM = """Kamu memberi label pada review aplikasi Mobile JKN (BPJS Kesehatan) dari Google Play.
Pilih SATU kategori untuk masalah UTAMA di setiap review:

- akun_login: masalah masuk/akun. Contoh: OTP atau SMS kode tidak masuk, captcha dianggap salah, logout sendiri, verifikasi wajah gagal, lupa password, tidak bisa daftar akun, NIK/password ditolak saat login.
- error_teknis: aplikasi bermasalah secara teknis. Contoh: tidak bisa dibuka, crash, lemot, loading terus, error, tidak bisa install/download, tidak kompatibel dengan Android, muncul "offline/koneksi buruk" padahal sinyal bagus, minta update terus.
- layanan: masalah pada fitur layanan. Contoh: gagal ambil antrean, jadwal/poli/dokter tidak muncul, rujukan, pindah faskes, data peserta salah, status kepesertaan, pembayaran/iuran, pengaduan tidak ditanggapi.
- keluhan_umum: mengeluh tapi tidak menyebut masalah spesifik. Contoh: "aplikasi jelek", "tidak berguna", "ribet".
- bukan_keluhan: pujian, terima kasih, saran netral, atau pertanyaan tanpa keluhan.

Aturan:
- Abaikan bintang; nilai dari isi teks saja.
- Kalau ada beberapa masalah, pilih yang paling ditekankan atau disebut pertama.
- Setiap review punya nomor id. Beri label untuk SEMUA nomor.
- Jawab HANYA dengan JSON array: [{"id": 1, "label": "<kategori>"}, ...] tanpa teks lain."""

EXAMPLES = [
    ("tiap login selalu captcha nya disangka salah padahal sudah benar", "akun_login"),
    ("aplikasi tidak bisa dibuka di hp android 9, keluar terus", "error_teknis"),
    ("mau ambil antrean poli gigi selalu gagal, kuota penuh terus", "layanan"),
    ("aplikasi gak guna, bikin ribet aja", "keluhan_umum"),
    ("sangat membantu, sekarang daftar berobat tidak perlu antri lama", "bukan_keluhan"),
]


def llm_settings(name: str | None = None) -> dict:
    cfg = load_config()
    s = dict(cfg["llm"])
    if name:
        s |= cfg["labelers"][name]
    s["name"] = name or "default"
    return s


def make_client(s: dict):
    from openai import OpenAI

    key_env = s.get("api_key_env")
    key = os.environ.get(key_env) if key_env else "lokal"
    if not key:
        raise RuntimeError(f"env {key_env} belum diisi")
    return OpenAI(api_key=key, base_url=s.get("base_url"), max_retries=3, timeout=180)


def build_user_message(texts: list[str]) -> str:
    ex = "\n".join(f'- "{t}" -> {lab}' for t, lab in EXAMPLES)
    items = [{"id": i + 1, "text": str(t)[:800]} for i, t in enumerate(texts)]
    return f"Contoh:\n{ex}\n\nReview yang harus dilabeli:\n{json.dumps(items, ensure_ascii=False)}"


def parse_response(text: str, valid: set[str], n: int) -> dict[int, str]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        raise ValueError("jawaban LLM tidak berisi JSON array")
    out = {}
    for item in json.loads(m.group(0)):
        try:
            i = int(item.get("id"))
        except (TypeError, ValueError, AttributeError):
            log.warning("id tidak valid diabaikan: %s", item)
            continue
        lab = str(item.get("label", "")).strip()
        if 1 <= i <= n and lab in valid:
            out[i] = lab
        else:
            log.warning("label tidak valid diabaikan: %s", item)
    return out


def label_batch(client, texts: list[str], s: dict) -> tuple[list[str | None], dict]:
    kw = {}
    if s.get("reasoning_effort"):
        kw["reasoning_effort"] = s["reasoning_effort"]
    if s.get("temperature") is not None:
        kw["temperature"] = s["temperature"]
    resp = client.chat.completions.create(
        model=s["model"],
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_user_message(texts)}],
        **kw,
    )
    got = parse_response(resp.choices[0].message.content, set(categories()), len(texts))
    u = getattr(resp, "usage", None)
    usage = {
        "input_tokens": getattr(u, "prompt_tokens", 0) or 0,
        "output_tokens": getattr(u, "completion_tokens", 0) or 0,
    }
    return [got.get(i + 1) for i in range(len(texts))], usage


def label_texts(texts: list[str], s: dict, client=None) -> tuple[list[str | None], dict]:
    client = client or make_client(s)
    size, wait = s["batch_size"], s.get("min_interval_s") or 0
    labels = []
    usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "failed_batches": 0}
    start = time.perf_counter()
    for i in range(0, len(texts), size):
        batch = texts[i : i + size]
        t0 = time.perf_counter()
        try:
            got, u = label_batch(client, batch, s)
        except Exception as e:
            log.error("batch %d gagal: %s", i // size, e)
            got, u = [None] * len(batch), {}
            usage["failed_batches"] += 1
        labels += got
        usage["requests"] += 1
        for k in ("input_tokens", "output_tokens"):
            usage[k] += u.get(k, 0)
        log.info("terlabel %d/%d", sum(lab is not None for lab in labels), len(texts))
        rest = wait - (time.perf_counter() - t0)
        if rest > 0 and i + size < len(texts):
            time.sleep(rest)
    pin, pout = s.get("price_per_1m") or [0, 0]
    usage["seconds"] = round(time.perf_counter() - start, 1)
    usage["cost_usd"] = round((usage["input_tokens"] * pin + usage["output_tokens"] * pout) / 1e6, 4)
    return labels, usage


def log_usage(s: dict, n: int, usage: dict, purpose: str):
    out = ROOT / "metrics" / "labeling_usage.csv"
    out.parent.mkdir(exist_ok=True)
    row = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "purpose": purpose,
        "labeler": s["name"],
        "model": s["model"],
        "reasoning_effort": s.get("reasoning_effort"),
        "n_reviews": n,
        **usage,
    }
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    log.info("biaya %s: %s", purpose, usage)


def pick_for_labeling(
    reviews: pd.DataFrame, labeled_ids, n: int, window_days: int | None = None, now: datetime | None = None
) -> pd.DataFrame:
    cfg = load_config()
    words = reviews["text"].fillna("").str.split().str.len()
    min_words = cfg["min_words"] if window_days is None else 1
    todo = reviews[(words >= min_words) & ~reviews["review_id"].isin(set(labeled_ids))]
    if window_days is not None:
        now = now or datetime.now(UTC).replace(tzinfo=None)
        todo = todo[todo["at"] >= pd.Timestamp(now) - pd.Timedelta(days=window_days)]
    return todo.sample(min(n, len(todo)), random_state=cfg["train"]["random_state"])


def label_reviews(
    reviews: pd.DataFrame, n: int, window_days: int | None = None, labeler: str | None = None
) -> pd.DataFrame:
    s = llm_settings(labeler)
    out_path = path("labels")
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=["review_id"])
    todo = pick_for_labeling(reviews, done["review_id"], n, window_days)
    if todo.empty:
        log.info("tidak ada review baru untuk dilabeli")
        return done

    labels, usage = label_texts(todo["text"].astype(str).tolist(), s)
    log_usage(s, len(todo), usage, "initial" if window_days is None else "monthly")
    now = datetime.now(UTC).isoformat(timespec="seconds")
    rows = [
        {
            "review_id": rid,
            "label": lab,
            "source": "llm",
            "model": s["model"],
            "reasoning_effort": s.get("reasoning_effort"),
            "prompt_version": s["prompt_version"],
            "labeled_at": now,
        }
        for rid, lab in zip(todo["review_id"], labels, strict=True)
        if lab is not None
    ]
    log.info("label baru tersimpan: %d dari %d", len(rows), len(todo))
    allr = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("review_id", keep="last")
    allr.to_parquet(out_path, index=False)
    return allr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--window-days", type=int, default=None)
    ap.add_argument("--labeler", default=None)
    args = ap.parse_args()
    reviews = pd.read_parquet(path("raw"))
    labels = label_reviews(reviews, args.n, args.window_days, labeler=args.labeler)
    print(labels["label"].value_counts())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
