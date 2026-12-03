import json
import os
import re
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from .config import ROOT, categories, load_config
from .model import normalize, oov_rate
from .train import champion_paths, evaluate

STOPWORDS = set(
    """
    yang dan di ke dari ini itu untuk dengan saya aku kami kita tidak tak gak ga nggak ngga enggak ada sudah udah
    bisa jadi tapi juga atau karena karna kalau kalo mau sama lagi aja saja nya apk app aplikasi aplikasinya jkn
    bpjs mobile tolong mohon sangat banget bgt sekali terus trus masih belum harus pas buat bikin malah kok sih
    deh dong kan lah pun para oleh pada dalam akan baru lebih jam hari kali min admin sering selalu kenapa
    padahal mudah gimana bagaimana apa coba tiap setiap semua sampai sekarang kok begitu gitu kayak seperti
    tetap tetapi namun hanya cuma bisanya pernah lama cepat bagus jelek tambah makin semakin lalu kemudian
    """.split()
)


def engine():
    url = os.environ.get("MONITORING_DB_URL", f"sqlite:///{ROOT / 'data' / 'monitoring.db'}")
    return create_engine(url)


def load_champion():
    model_path, meta_path = champion_paths()
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return joblib.load(model_path), meta


def predict_df(model, df: pd.DataFrame) -> pd.DataFrame:
    proba = model.predict_proba(df["text"].fillna(""))
    out = df[["review_id", "at", "score", "thumbs_up", "app_version"]].copy()
    out["pred"] = model.classes_[proba.argmax(1)]
    out["confidence"] = proba.max(1)
    return out


def predict_missing(model, raw: pd.DataFrame, existing: pd.DataFrame | None) -> tuple[pd.DataFrame | None, int]:
    if existing is None:
        todo = raw
    else:
        todo = raw[~raw["review_id"].isin(existing["review_id"])]
    if todo.empty:
        return existing, 0
    fresh = predict_df(model, todo)
    allp = fresh if existing is None else pd.concat([existing, fresh], ignore_index=True)
    return allp, len(fresh)


def psi(expected: pd.Series, actual: pd.Series, eps: float = 1e-4) -> float:
    cats = categories()
    e = expected.reindex(cats).fillna(0) + eps
    a = actual.reindex(cats).fillna(0) + eps
    e, a = e / e.sum(), a / a.sum()
    return float(((a - e) * np.log(a / e)).sum())


def weekly_stats(model, preds: pd.DataFrame, texts: pd.DataFrame, week_start) -> dict:
    cfg = load_config()["drift"]
    ws = pd.Timestamp(week_start).normalize()
    wk = pd.Timedelta(weeks=1)

    def window(df, a, b):
        return df[(df["at"] >= ws + a * wk) & (df["at"] < ws + b * wk)]

    this = window(preds, 0, 1)
    ref = window(preds, -4, 0)
    hist = window(preds, -cfg["history_weeks"], 0)
    ref_texts = window(texts, -4, 0)

    row = {
        "week_start": ws.date().isoformat(),
        "n_reviews": len(this),
        "mean_confidence": float(this["confidence"].mean()) if len(this) else 0.0,
        "low_conf_share": float((this["confidence"] < 0.5).mean()) if len(this) else 0.0,
        "share_1_2_star": float((this["score"] <= 2).mean()) if len(this) else 0.0,
        "oov_rate": oov_rate(model, window(texts, 0, 1)["text"].fillna("")),
        "oov_rate_ref": oov_rate(model, ref_texts["text"].fillna("")) if len(ref_texts) else None,
        "psi_4w": psi(ref["pred"].value_counts(normalize=True), this["pred"].value_counts(normalize=True))
        if len(ref) >= cfg["min_reference"] and len(this)
        else None,
    }

    week_idx = np.floor((hist["at"] - ws) / wk).astype(int)
    weekly = hist.groupby([week_idx, hist["pred"]]).size().unstack(fill_value=0)
    weekly = weekly.reindex(sorted(set(week_idx)), fill_value=0)
    spikes = []
    series = {"total": weekly.sum(axis=1)} | {c: weekly.get(c, pd.Series(0, index=weekly.index)) for c in categories()}
    for name, prev in series.items():
        n_this = len(this) if name == "total" else int((this["pred"] == name).sum())
        if name != "total":
            row[f"n_{name}"] = n_this
        if len(prev) >= 1 and n_this >= cfg["spike_min_count"]:
            ratio = n_this / max(float(prev.median()), 1.0)
            if ratio >= cfg["spike_ratio"]:
                spikes.append(f"{name} ({ratio:.1f}x)")
    row["spikes"] = ", ".join(spikes)
    row["spike_alert"] = bool(spikes)
    row["drift_alert"] = bool(
        (row["psi_4w"] is not None and row["psi_4w"] > cfg["psi_alert"])
        or (row["oov_rate_ref"] is not None and row["oov_rate"] - row["oov_rate_ref"] > cfg["oov_increase_alert"])
    )
    return row


def urgency_ranking(preds: pd.DataFrame, week_start) -> pd.DataFrame:
    ws = pd.Timestamp(week_start).normalize()
    wk = pd.Timedelta(weeks=1)
    week = preds[(preds["at"] >= ws) & (preds["at"] < ws + wk)]
    prev = preds[(preds["at"] >= ws - wk) & (preds["at"] < ws)]
    has_prev = len(prev) > 0
    rows = []
    for c in [c for c in categories() if c != "bukan_keluhan"]:
        w, p = week[week["pred"] == c], prev[prev["pred"] == c]
        affected = len(w) + int(w["thumbs_up"].sum())
        growth = (len(w) + 1) / (len(p) + 1) if has_prev else 1.0
        rows.append(
            {
                "week_start": ws.date().isoformat(),
                "category": c,
                "this_week": len(w),
                "last_week": len(p),
                "affected_users": affected,
                "growth": round(growth, 2),
                "urgency": round(affected * growth, 1),
            }
        )
    return pd.DataFrame(rows).sort_values("urgency", ascending=False).reset_index(drop=True)


def _doc_freq(texts) -> Counter:
    c = Counter()
    for t in texts:
        c.update({w for w in re.findall(r"[a-z]+", normalize(t)) if len(w) >= 3 and w not in STOPWORDS})
    return c


def rising_terms(texts: pd.DataFrame, week_start, top: int | None = None, min_count: int | None = None):
    cfg = load_config()["drift"]
    top = top or cfg["rising_top"]
    min_count = min_count or cfg["rising_min_count"]
    ws = pd.Timestamp(week_start).normalize()
    wk = pd.Timedelta(weeks=1)
    this = texts[(texts["at"] >= ws) & (texts["at"] < ws + wk)]["text"].fillna("")
    ref = texts[(texts["at"] >= ws - 4 * wk) & (texts["at"] < ws)]["text"].fillna("")
    ct, cr = _doc_freq(this), _doc_freq(ref)
    n_this, n_ref = max(len(this), 1), max(len(ref), 1)
    rows = []
    for term, n in ct.items():
        if n < min_count:
            continue
        share, share_ref = n / n_this, cr.get(term, 0) / n_ref
        rows.append(
            {
                "week_start": ws.date().isoformat(),
                "term": term,
                "n_this_week": n,
                "share_this_week": round(share, 4),
                "share_ref": round(share_ref, 4),
                "lift": round((share + 0.01) / (share_ref + 0.01), 2),
            }
        )
    cols = ["week_start", "term", "n_this_week", "share_this_week", "share_ref", "lift"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["lift", "n_this_week"], ascending=False).head(top).reset_index(drop=True)


def score_on_labels(model, df_labeled: pd.DataFrame) -> dict:
    return evaluate(df_labeled["label"], model.predict(df_labeled["text"].fillna("")))


def retrain_threshold(meta: dict) -> float | None:
    reference_f1 = meta.get("test_llm", {}).get("macro_f1")
    return None if reference_f1 is None else reference_f1 - load_config()["retrain"]["f1_drop_threshold"]


def needs_retrain(current_f1: float, meta: dict) -> bool:
    threshold = retrain_threshold(meta)
    return threshold is None or current_f1 < threshold


def write_row(table: str, row: dict):
    pd.DataFrame([row]).to_sql(table, engine(), if_exists="append", index=False)


def mark_retrained(date: str, reason: str, promoted: bool):
    with engine().begin() as con:
        con.execute(
            text("UPDATE monitoring_monthly SET retrained = :r, promoted = :p WHERE date = :d AND reason = :k"),
            {"r": True, "p": promoted, "d": date, "k": reason},
        )
