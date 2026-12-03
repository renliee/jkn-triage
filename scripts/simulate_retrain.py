import argparse

import numpy as np
import pandas as pd

from jkn_triage.config import load_config, path
from jkn_triage.monitor import load_champion
from jkn_triage.train import evaluate


def macro(y, p, idx) -> float:
    return evaluate(y[idx], p[idx])["macro_f1"]


def simulate(y, p, n: int, drop: float, runs: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    reference = evaluate(y, p)["macro_f1"]
    monthly = np.array([macro(y, p, rng.integers(0, len(y), n)) for _ in range(runs)])
    noisy_ref = np.array([macro(y, p, rng.integers(0, len(y), len(y))) for _ in range(runs)])
    return {
        "n_test_llm": len(y),
        "n_bulanan": n,
        "acuan": reference,
        "batas": reference - drop,
        "rentang95": [float(v) for v in np.percentile(monthly, [2.5, 97.5])],
        "peluang_acuan_tetap": float((monthly < reference - drop).mean()),
        "peluang_acuan_ikut_acak": float((monthly < noisy_ref - drop).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20000)
    args = ap.parse_args()
    cfg = load_config()
    labels = pd.read_parquet(path("test_llm"))[["review_id", "label"]]
    df = labels.merge(pd.read_parquet(path("raw"))[["review_id", "text"]], on="review_id")
    model, _ = load_champion()
    y, p = df["label"].to_numpy(), np.asarray(model.predict(df["text"]))
    rt = cfg["retrain"]
    out = simulate(y, p, rt["monthly_label_sample"], rt["f1_drop_threshold"], args.runs, cfg["train"]["random_state"])
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
