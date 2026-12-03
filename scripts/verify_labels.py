import logging
import math
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from jkn_triage.config import categories, load_config, path
from jkn_triage.label_llm import label_texts, llm_settings, log_usage


def export(out_csv: str):
    if Path(out_csv).exists():
        sys.exit(f"{out_csv} sudah ada dan tidak ditimpa, pakai nama file lain")
    cfg = load_config()
    reviews = pd.read_parquet(path("raw"))
    words = reviews["text"].fillna("").str.split().str.len()
    pool = reviews[words >= cfg["min_words"]]
    sample = pool.sample(min(cfg["verification"]["n_human"], len(pool)), random_state=cfg["train"]["random_state"])
    out = sample[["review_id", "text"]].assign(label_manusia="", catatan="")
    out.to_csv(out_csv, index=False)
    print(f"{len(out)} review diekspor ke {out_csv}")
    print(f"isi kolom label_manusia dengan salah satu: {', '.join(categories())}")
    print("label LLM sengaja tidak ditampilkan supaya penilai tidak ikut-ikutan")


def human_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label_manusia"] = df["label_manusia"].astype(str).str.strip()
    return df[df["label_manusia"].isin(categories())].reset_index(drop=True)


def score(df: pd.DataFrame) -> dict:
    df = human_rows(df)
    n = len(df)
    pred = df["label_llm"].fillna("gagal").astype(str)
    agree = float((pred == df["label_manusia"]).mean()) if n else 0.0
    return {
        "n": n,
        "agreement": agree,
        "ci95": 1.96 * math.sqrt(agree * (1 - agree) / n) if n else None,
        "cohen_kappa": float(cohen_kappa_score(df["label_manusia"], pred)) if n else None,
        "macro_f1": float(f1_score(df["label_manusia"], pred, labels=categories(), average="macro", zero_division=0)),
        "n_missing": int(df["label_llm"].isna().sum()),
    }


def report(df: pd.DataFrame, res: dict):
    print(f"dicek: {res['n']} review, gagal dilabeli LLM: {res['n_missing']}")
    print(f"kecocokan LLM vs manusia: {res['agreement']:.0%} (+-{res['ci95']:.0%})")
    print(f"cohen kappa: {res['cohen_kappa']:.2f}, macro-F1: {res['macro_f1']:.2f}")
    cats = categories()
    filled = human_rows(df)
    cm = confusion_matrix(filled["label_manusia"], filled["label_llm"].fillna("gagal"), labels=cats)
    print(pd.DataFrame(cm, index=[f"manusia:{c}" for c in cats], columns=[f"llm:{c}" for c in cats]))
    ok = res["agreement"] >= load_config()["verification"]["min_agreement"]
    print("lulus" if ok else "belum lulus, perbaiki definisi kategori di prompt")


def score_file(csv: str, labeler: str | None = None) -> dict:
    df = human_rows(pd.read_csv(csv))
    s = llm_settings(labeler)
    labels, usage = label_texts(df["text"].astype(str).tolist(), s)
    log_usage(s, len(df), usage, "verification")
    df["label_llm"] = labels
    df.to_csv(Path(csv).with_name(Path(csv).stem + "_hasil.csv"), index=False)
    res = score(df)
    report(df, res)
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cmd, csv = sys.argv[1], sys.argv[2]
    if cmd == "export":
        export(csv)
    else:
        score_file(csv, sys.argv[3] if len(sys.argv) > 3 else None)
