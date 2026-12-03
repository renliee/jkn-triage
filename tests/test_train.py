import json
from unittest.mock import MagicMock

import joblib
import pandas as pd
import pytest

from jkn_triage import train


@pytest.fixture
def data(tmp_path, monkeypatch):
    ids = list("abcdef")
    pd.DataFrame(
        {"review_id": ids, "at": pd.date_range("2026-01-01", periods=6), "text": [f"review {i}" for i in ids]}
    ).to_parquet(tmp_path / "raw.parquet", index=False)
    pd.DataFrame({"review_id": ids, "label": ["layanan"] * 6}).to_parquet(tmp_path / "labels.parquet", index=False)
    splits = tmp_path / "splits"
    splits.mkdir()
    pd.DataFrame({"review_id": ["b"]}).to_csv(splits / "test_llm_ids.csv", index=False)
    pd.DataFrame({"review_id": ["c", "z"]}).to_csv(splits / "test_human_ids.csv", index=False)
    pd.DataFrame({"review_id": ["b"], "label": ["layanan"]}).to_parquet(tmp_path / "test_llm.parquet", index=False)
    paths = {
        "raw": tmp_path / "raw.parquet",
        "labels": tmp_path / "labels.parquet",
        "splits": splits,
        "test_llm": tmp_path / "test_llm.parquet",
    }
    monkeypatch.setattr(train, "path", paths.__getitem__)
    return paths


def test_training_data_excludes_both_test_sets(data):
    assert list(train.load_training_data()["review_id"]) == list("adef")


def test_training_refuses_without_split_file(data):
    (data["splits"] / "test_human_ids.csv").unlink()
    with pytest.raises(FileNotFoundError):
        train.load_training_data()


def test_data_tags_hash_labels_and_splits(data):
    tags = train.data_tags()
    assert set(tags) == {"data_md5_labels", "data_md5_test_llm_ids", "data_md5_test_human_ids"}
    assert all(len(v) == 32 for v in tags.values())
    before = tags["data_md5_test_llm_ids"]
    pd.DataFrame({"review_id": ["b", "d"]}).to_csv(data["splits"] / "test_llm_ids.csv", index=False)
    assert train.data_tags()["data_md5_test_llm_ids"] != before


class Constant:
    def __init__(self, label):
        self.label = label

    def predict(self, texts):
        return [self.label] * len(texts)


@pytest.fixture
def training(data, tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train, "champion_paths", lambda: (models / "champion.joblib", models / "champion.json"))
    mlflow = MagicMock()
    mlflow.start_run.return_value.__enter__.return_value.info.run_id = "run-tes"
    monkeypatch.setattr(train, "mlflow", mlflow)
    monkeypatch.setattr(train, "keyword_baseline", lambda texts: ["error_teknis"] * len(texts))
    cv = pd.DataFrame({"param_clf__C": [1], "mean_test_score": [0.5]})
    monkeypatch.setattr(train, "tune", lambda df, cfg: (Constant("layanan"), {"clf__C": 1}, cv))
    return models


def test_promotion_stores_test_llm_score(training):
    result = train.train_and_maybe_promote()
    assert result["promoted"]
    meta = json.loads((training / "champion.json").read_text())
    assert meta["test_llm"] == {"macro_f1": 1.0, "accuracy": 1.0, "n": 1}


def test_gate_uses_time_split_not_test_llm(training, data):
    pd.DataFrame({"review_id": ["b"], "label": ["akun_login"]}).to_parquet(data["test_llm"], index=False)
    result = train.train_and_maybe_promote()
    assert result["test_llm"]["macro_f1"] == 0 and result["promoted"]


def test_rejected_model_keeps_old_reference(training):
    joblib.dump(Constant("layanan"), training / "champion.joblib")
    (training / "champion.json").write_text('{"test_llm": {"macro_f1": 0.85}}')
    assert not train.train_and_maybe_promote()["promoted"]
    assert json.loads((training / "champion.json").read_text()) == {"test_llm": {"macro_f1": 0.85}}


def test_test_llm_score_refuses_missing_reviews(data):
    pd.DataFrame({"review_id": ["b", "tidak_ada"], "label": ["layanan"] * 2}).to_parquet(data["test_llm"], index=False)
    with pytest.raises(ValueError, match="1 dari 2"):
        train.score_test_llm(Constant("layanan"))
