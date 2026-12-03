import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from jkn_triage.config import ROOT, categories, load_config, path
from scripts.verify_labels import human_rows

SPLITS = ROOT / "data" / "splits"
TEST_LLM_LABELS = ROOT / "data" / "labels" / "test_llm_labels.parquet"
HUMAN = ROOT / "verifikasi.csv"
VAL_FRACTION = 0.15
PROJECT = "jkn-triage-gslc"
SEED = load_config()["train"]["random_state"]


def is_short(texts: pd.Series, min_words: int) -> pd.Series:
    return texts.fillna("").str.split().str.len() < min_words


def drop_ids(labels: pd.DataFrame, id_sets: dict[str, set]) -> tuple[pd.DataFrame, dict]:
    dropped = {}
    for name, ids in id_sets.items():
        hit = labels["review_id"].isin(ids)
        dropped[name] = int(hit.sum())
        labels = labels[~hit]
    return labels, dropped


def test_id_sets() -> dict[str, set]:
    return {name: set(pd.read_csv(SPLITS / f"{name}.csv")["review_id"]) for name in ("test_human_ids", "test_llm_ids")}


def load_train() -> tuple[pd.DataFrame, dict]:
    raw = pd.read_parquet(path("raw"))[["review_id", "at", "text"]]
    labels, dropped = drop_ids(pd.read_parquet(path("labels")), test_id_sets())
    df = raw.merge(labels[["review_id", "label", "batch"]], on="review_id").dropna(subset=["text"])
    return df.sort_values("at").reset_index(drop=True), dropped


def split_val(df: pd.DataFrame, fraction: float = VAL_FRACTION) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("at").reset_index(drop=True)
    cut = int(len(df) * (1 - fraction))
    return df.iloc[:cut], df.iloc[cut:]


def with_text(labels: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_parquet(path("raw"))[["review_id", "text"]]
    return labels[["review_id", "label"]].merge(raw, on="review_id")


def load_test_sets() -> dict[str, pd.DataFrame]:
    human = human_rows(pd.read_csv(HUMAN)).rename(columns={"label_manusia": "label"})
    return {"test_llm": with_text(pd.read_parquet(TEST_LLM_LABELS)), "test_human": with_text(human)}


def class_weights(labels) -> np.ndarray:
    counts = pd.Series(labels).value_counts().reindex(categories(), fill_value=0).to_numpy()
    return len(labels) / (len(categories()) * np.maximum(counts, 1))


def scores(y_true, y_pred) -> dict:
    y_true, y_pred = list(y_true), list(y_pred)
    out = {"n": len(y_true), "macro_f1": None, "accuracy": None}
    if not y_true:
        return out | {f"f1_{c}": None for c in categories()} | {f"n_{c}": 0 for c in categories()}
    present = [c for c in categories() if c in y_true]
    out["macro_f1"] = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    per = f1_score(y_true, y_pred, labels=categories(), average=None, zero_division=0)
    for c, f in zip(categories(), per, strict=True):
        support = y_true.count(c)
        out[f"f1_{c}"] = float(f) if support else None
        out[f"n_{c}"] = support
    return out


def subset_scores(texts: pd.Series, y_true, y_pred) -> list[dict]:
    short = is_short(texts.reset_index(drop=True), load_config()["min_words"]).to_numpy()
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return [
        {"subset": "semua"} | scores(y_true, y_pred),
        {"subset": "pendek"} | scores(y_true[short], y_pred[short]),
        {"subset": "panjang"} | scores(y_true[~short], y_pred[~short]),
    ]
