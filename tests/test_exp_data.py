import itertools

import numpy as np
import pandas as pd
import yaml

from jkn_triage.config import ROOT, categories
from scripts import exp_data


def sweep(name):
    return yaml.safe_load((ROOT / "sweeps" / f"{name}.yaml").read_text())


def test_drop_ids_counts_each_set():
    labels = pd.DataFrame({"review_id": list("abcdef"), "label": ["layanan"] * 6})
    kept, dropped = exp_data.drop_ids(labels, {"test_human_ids": {"a", "b"}, "test_llm_ids": {"z"}})
    assert list(kept["review_id"]) == list("cdef")
    assert dropped == {"test_human_ids": 2, "test_llm_ids": 0}


def test_split_val_takes_newest_rows():
    df = pd.DataFrame({"at": pd.date_range("2026-01-01", periods=20)[::-1], "text": ["x"] * 20})
    train, val = exp_data.split_val(df, 0.15)
    assert len(val) == 3 and train["at"].max() < val["at"].min()


def test_scores_leave_empty_subset_and_missing_category_blank():
    s = exp_data.scores(["layanan", "layanan"], ["layanan", "akun_login"])
    assert s["n"] == 2 and s["accuracy"] == 0.5
    assert s["f1_bukan_keluhan"] is None and s["n_layanan"] == 2
    empty = exp_data.scores([], [])
    assert empty["n"] == 0 and empty["macro_f1"] is None


def test_macro_f1_ignores_category_absent_from_truth():
    s = exp_data.scores(["bukan_keluhan"] * 3 + ["error_teknis"], ["bukan_keluhan"] * 2 + ["layanan", "error_teknis"])
    assert s["f1_layanan"] is None
    assert np.isclose(s["macro_f1"], (0.8 + 1.0) / 2)


def test_subset_scores_split_by_word_count():
    texts = pd.Series(["oke", "otp tidak masuk dari kemarin"])
    rows = exp_data.subset_scores(texts, ["bukan_keluhan", "akun_login"], ["bukan_keluhan", "layanan"])
    assert [r["n"] for r in rows] == [2, 1, 1]
    assert rows[1]["accuracy"] == 1.0 and rows[2]["accuracy"] == 0.0


def test_class_weights_balanced():
    w = exp_data.class_weights(["akun_login"] * 6 + ["layanan"] * 2 + ["error_teknis"] * 2)
    assert len(w) == len(categories())
    assert np.isclose(w[categories().index("akun_login")] * 6, w[categories().index("layanan")] * 2)


def test_sweeps_meet_gslc_rules():
    for name in ("mlp", "indobert"):
        cfg = sweep(name)
        tuned = [k for k, v in cfg["parameters"].items() if "values" in v or "distribution" in v]
        assert len(tuned) >= 3
        assert cfg["parameters"]["epochs"]["value"] >= 2
        assert cfg["metric"] == {"name": "val_macro_f1", "goal": "maximize"}


def test_mlp_grid_has_8_runs():
    p = sweep("mlp")["parameters"]
    grid = [p[k]["values"] for k in p if "values" in p[k]]
    assert sweep("mlp")["method"] == "grid" and len(list(itertools.product(*grid))) == 8


def test_indobert_learning_rate_range_is_numeric():
    lr = sweep("indobert")["parameters"]["learning_rate"]
    assert sweep("indobert")["method"] == "bayes"
    assert lr["distribution"] == "log_uniform_values" and lr["min"] == 1e-5 and lr["max"] == 5e-5
