import argparse
import logging
import sys
from datetime import UTC, datetime

import pandas as pd

from jkn_triage.config import load_config, path
from jkn_triage.label_llm import label_texts, llm_settings, log_usage
from scripts.exp_data import HUMAN, SPLITS, TEST_LLM_LABELS, is_short


def pick_test(raw: pd.DataFrame, exclude: set, n: int, min_words: int, seed: int) -> pd.DataFrame:
    n_short = round(n * is_short(raw["text"], min_words).mean())
    pool = raw[~raw["review_id"].isin(exclude)]
    short = is_short(pool["text"], min_words)
    picked = pd.concat(
        [pool[short].sample(n_short, random_state=seed), pool[~short].sample(n - n_short, random_state=seed)]
    )
    return picked.sample(frac=1, random_state=seed)


def pick_batch(raw: pd.DataFrame, exclude: set, n: int, seed: int) -> pd.DataFrame:
    pool = raw[~raw["review_id"].isin(exclude)]
    return pool.sample(min(n, len(pool)), random_state=seed)


def label_all(texts: list[str], s: dict) -> tuple[list[str | None], dict]:
    labels, usage = label_texts(texts, s)
    miss = [i for i, lab in enumerate(labels) if lab is None]
    if miss:
        logging.info("ulang %d review yang gagal dilabeli", len(miss))
        again, u = label_texts([texts[i] for i in miss], s)
        for i, lab in zip(miss, again, strict=True):
            labels[i] = lab
        for k in ("input_tokens", "output_tokens", "requests", "failed_batches", "seconds", "cost_usd"):
            usage[k] = round(usage[k] + u[k], 4)
    return labels, usage


def to_rows(ids, labels, s: dict, batch: int) -> pd.DataFrame:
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
            "batch": batch,
        }
        for rid, lab in zip(ids, labels, strict=True)
        if lab is not None
    ]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--n-batch", type=int, default=2000)
    args = ap.parse_args()

    cfg = load_config()
    seed, min_words = cfg["train"]["random_state"], cfg["min_words"]
    s = llm_settings("luna_medium")
    raw = pd.read_parquet(path("raw"))
    done = pd.read_parquet(path("labels"))
    if "batch" in done and (done["batch"] == 2).any():
        sys.exit("batch kedua sudah ada di labels.parquet, tidak dijalankan ulang")
    human = pd.read_csv(HUMAN)

    SPLITS.mkdir(exist_ok=True)
    human[["review_id"]].to_csv(SPLITS / "test_human_ids.csv", index=False)

    test_ids_path = SPLITS / "test_llm_ids.csv"
    if test_ids_path.exists():
        test_sampled = pd.read_csv(test_ids_path)["review_id"]
        logging.info("set ujian llm sudah ada (%d id), lanjut ke batch kedua", len(test_sampled))
    else:
        test = pick_test(raw, set(done["review_id"]) | set(human["review_id"]), args.n_test, min_words, seed)
        labels, usage = label_all(test["text"].astype(str).tolist(), s)
        log_usage(s, len(test), usage, "test_llm")
        rows = to_rows(test["review_id"], labels, s, batch=0)
        rows.to_parquet(TEST_LLM_LABELS, index=False)
        rows[["review_id"]].to_csv(test_ids_path, index=False)
        test_sampled = test["review_id"]
        logging.info("set ujian llm: %d dari %d terlabel", len(rows), len(test))

    exclude = set(done["review_id"]) | set(human["review_id"]) | set(test_sampled)
    batch = pick_batch(raw, exclude, args.n_batch, seed)
    labels, usage = label_all(batch["text"].astype(str).tolist(), s)
    log_usage(s, len(batch), usage, "batch2")
    rows = to_rows(batch["review_id"], labels, s, batch=2)
    if "batch" not in done:
        done["batch"] = 1
    out = pd.concat([done, rows], ignore_index=True)
    out["batch"] = out["batch"].astype(int)
    out.to_parquet(path("labels"), index=False)
    logging.info("batch kedua: %d dari %d terlabel, total label %d", len(rows), len(batch), len(out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
