import pandas as pd

from scripts.prepare_experiment import is_short, pick_batch, pick_test


def raw_df(n_short=450, n_long=550):
    texts = ["oke"] * n_short + ["otp tidak masuk dari kemarin sore"] * n_long
    return pd.DataFrame({"review_id": [f"r{i}" for i in range(len(texts))], "text": texts})


def test_pick_test_follows_short_share_of_all_data():
    raw = raw_df()
    labeled = set(raw.loc[raw["text"].str.len() > 5, "review_id"][:300])
    test = pick_test(raw, labeled, 100, min_words=5, seed=42)
    assert len(test) == 100 and test["review_id"].is_unique
    assert is_short(test["text"], 5).sum() == 45
    assert not set(test["review_id"]) & labeled


def test_pick_batch_skips_excluded_and_keeps_short_reviews():
    raw = raw_df()
    exclude = set(raw["review_id"][400:900])
    batch = pick_batch(raw, exclude, 300, seed=42)
    assert len(batch) == 300 and not set(batch["review_id"]) & exclude
    assert is_short(batch["text"], 5).any()
