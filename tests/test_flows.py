import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import create_engine

from flows import pipeline
from flows.pipeline import deployments
from jkn_triage import label_llm, monitor
from jkn_triage.model import build_model
from tests.test_dashboards import sql_columns


def test_schedules_use_jakarta_time():
    weekly, monthly = deployments()
    assert weekly.schedules[0].schedule.timezone == "Asia/Jakarta"
    assert weekly.schedules[0].schedule.cron == "0 7 * * 2"
    assert monthly.schedules[0].schedule.cron == "0 8 1 * *"


def _raw_from_seed(seed_df):
    return pd.DataFrame(
        {
            "review_id": seed_df["id"].astype(str),
            "at": seed_df["at"],
            "score": seed_df["score"],
            "text": seed_df["text"],
            "app_version": seed_df["app_version"].astype("string"),
            "thumbs_up": 0,
            "reply": None,
        }
    )


def _week_mask(raw, *week_starts):
    wk = pd.Timedelta(weeks=1)
    mask = pd.Series(False, index=raw.index)
    for w in week_starts:
        mask |= (raw["at"] >= pd.Timestamp(w)) & (raw["at"] < pd.Timestamp(w) + wk)
    return mask


def test_predict_missing_mengisi_minggu_bolong(seed_df):
    raw = _raw_from_seed(seed_df)
    model = build_model().fit(seed_df["text"], seed_df["label"])
    done = monitor.predict_df(model, raw[_week_mask(raw, "2026-09-07", "2026-09-21")])
    assert 0 < len(done) < len(raw)

    allp, n_new = monitor.predict_missing(model, raw, done)

    assert n_new == len(raw) - len(done)
    assert set(allp["review_id"]) == set(raw["review_id"])
    assert not allp["review_id"].duplicated().any()
    kept = allp[allp["review_id"].isin(done["review_id"])].set_index("review_id")
    assert kept["pred"].equals(done.set_index("review_id").loc[kept.index, "pred"])


def test_predict_missing_tanpa_prediksi_lama_dan_tanpa_sisa(seed_df):
    raw = _raw_from_seed(seed_df)
    model = build_model().fit(seed_df["text"], seed_df["label"])
    allp, n_new = monitor.predict_missing(model, raw, None)
    assert n_new == len(raw)
    again, n_again = monitor.predict_missing(model, raw, allp)
    assert n_again == 0 and len(again) == len(allp)


def test_weekly_memprediksi_ulang_review_dari_minggu_yang_gagal(seed_df, tmp_path, monkeypatch):
    raw = _raw_from_seed(seed_df)
    model = build_model().fit(seed_df["text"], seed_df["label"])
    paths = {"raw": tmp_path / "raw.parquet", "predictions": tmp_path / "predictions.parquet"}
    raw.to_parquet(paths["raw"], index=False)
    earlier = monitor.predict_df(model, raw[_week_mask(raw, "2026-09-07", "2026-09-14")])
    earlier.to_parquet(paths["predictions"], index=False)

    monkeypatch.setattr(pipeline, "path", paths.__getitem__)
    monkeypatch.setattr(monitor, "load_champion", lambda: (model, {}))
    monkeypatch.setattr(monitor, "engine", lambda: create_engine(f"sqlite:///{tmp_path / 'm.db'}"))

    row = pipeline.predict_and_monitor.fn(pd.Timestamp("2026-10-05"))

    assert row is not None and row["week_start"] == "2026-10-05"
    assert set(pd.read_parquet(paths["predictions"])["review_id"]) == set(raw["review_id"])
    assert pipeline.predict_and_monitor.fn(pd.Timestamp("2026-10-05")) is None
    stored = pd.read_sql("select * from monitoring_weekly", monitor.engine())
    assert len(stored) == 1


def test_monthly_scores_only_on_new_labels_from_last_30_days(tmp_path, monkeypatch):
    now = datetime.now(UTC).replace(tzinfo=None)
    raw = pd.DataFrame(
        {
            "review_id": [f"r{i}" for i in range(1200)],
            "at": [now - timedelta(days=i % 60, hours=1) for i in range(1200)],
            "text": ["aplikasi error terus tidak bisa dibuka"] * 1200,
        }
    )
    old = pd.DataFrame({"review_id": raw["review_id"].iloc[:100], "label": "error_teknis"})
    paths = {"raw": tmp_path / "raw.parquet", "labels": tmp_path / "labels.parquet"}
    raw.to_parquet(paths["raw"], index=False)
    old.to_parquet(paths["labels"], index=False)
    scored = {}

    def fake_score(model, df):
        scored["df"] = df
        return {"macro_f1": 0.9, "accuracy": 0.9}

    monkeypatch.setattr(pipeline, "path", paths.__getitem__)
    monkeypatch.setattr(label_llm, "path", paths.__getitem__)
    monkeypatch.setattr(label_llm, "label_texts", lambda texts, s, client=None: (["error_teknis"] * len(texts), {}))
    monkeypatch.setattr(label_llm, "log_usage", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "get_run_logger", lambda: logging.getLogger("tes"))
    monkeypatch.setattr(monitor, "load_champion", lambda: (None, {"test_llm": {"macro_f1": 0.9}}))
    monkeypatch.setattr(monitor, "score_on_labels", fake_score)
    monkeypatch.setattr(pipeline, "push_data_task", lambda: None)
    monkeypatch.setattr(monitor, "engine", lambda: create_engine(f"sqlite:///{tmp_path / 'm.db'}"))

    pipeline.monthly_flow.fn()

    df = scored["df"]
    assert len(df) == 300
    assert not set(df["review_id"]) & set(old["review_id"])
    assert df["at"].min() >= now - timedelta(days=30)
    assert (now - df["at"]).dt.days.max() >= 25
    row = pd.read_sql("select * from monitoring_monthly", monitor.engine()).iloc[0]
    assert row["n_new_labels"] == 300 and not row["retrained"]


def test_push_data_skips_without_azure_credentials(monkeypatch):
    for k in pipeline.AZURE_CREDS:
        monkeypatch.delenv(k, raising=False)
    calls = []
    assert pipeline.push_data(run=lambda *a, **k: calls.append(a)) is None
    assert calls == []


def test_push_data_adds_then_pushes_raw_and_labels(tmp_path, monkeypatch):
    paths = {"raw": tmp_path / "raw.parquet", "labels": tmp_path / "labels.parquet"}
    monkeypatch.setattr(pipeline, "path", paths.__getitem__)
    monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", "tes")
    calls = []

    def fake_run(cmd, cwd, check):
        assert check
        calls.append(cmd[:2])
        for p in paths.values():
            p.with_name(p.name + ".dvc").write_text(f"outs:\n- md5: md5-{p.stem}\n  path: {p.name}\n")

    versions = pipeline.push_data(run=fake_run)
    assert calls == [["dvc", "add"], ["dvc", "push"]]
    assert versions == {"raw.parquet": "md5-raw", "labels.parquet": "md5-labels"}


@pytest.fixture
def monthly(tmp_path, monkeypatch):
    raw = pd.DataFrame({"review_id": ["r1"], "at": [datetime.now(UTC).replace(tzinfo=None)], "text": ["a b c d e"]})
    paths = {"raw": tmp_path / "raw.parquet", "labels": tmp_path / "labels.parquet"}
    raw.to_parquet(paths["raw"], index=False)
    order = []

    def fake_label(*a, **k):
        labels = pd.DataFrame({"review_id": ["r1"], "label": ["layanan"]})
        labels.to_parquet(paths["labels"], index=False)
        order.append("label")
        return labels

    def set_score(f1):
        def fake_score(model, df):
            order.append("score")
            return {"macro_f1": f1, "accuracy": f1}

        monkeypatch.setattr(monitor, "score_on_labels", fake_score)

    def set_push(result):
        def fake_push():
            assert paths["labels"].exists()
            order.append("push")
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(pipeline, "push_data_task", fake_push)

    monkeypatch.setattr(pipeline, "path", paths.__getitem__)
    monkeypatch.setattr(pipeline, "get_run_logger", lambda: logging.getLogger("tes"))
    monkeypatch.setattr(label_llm, "label_reviews", fake_label)
    monkeypatch.setattr(monitor, "load_champion", lambda: (None, {"test_llm": {"macro_f1": 0.9}}))
    monkeypatch.setattr(monitor, "engine", lambda: create_engine(f"sqlite:///{tmp_path / 'm.db'}"))
    write_row = monitor.write_row

    def spy_write(table, row):
        order.append("write")
        write_row(table, row)

    def fake_train(reason):
        order.append("train")
        return {"promoted": True}

    monkeypatch.setattr(monitor, "write_row", spy_write)
    monkeypatch.setattr(pipeline.train, "train_and_maybe_promote", fake_train)
    set_score(0.9)
    set_push({"raw.parquet": "x", "labels.parquet": "y"})

    def row():
        rows = pd.read_sql("select * from monitoring_monthly", monitor.engine())
        assert len(rows) == 1
        return rows.iloc[0]

    return SimpleNamespace(order=order, set_score=set_score, set_push=set_push, row=row)


def test_monthly_pushes_after_score_saved_even_without_retrain(monthly):
    pipeline.monthly_flow.fn()
    assert monthly.order == ["label", "score", "write", "push"]
    assert not monthly.row()["retrained"]
    assert abs(monthly.row()["retrain_threshold"] - 0.85) < 1e-9
    assert set(monthly.row().index) == sql_columns("monitoring_monthly")


def test_monthly_pushes_once_before_retrain(monthly):
    monthly.set_score(0.5)
    pipeline.monthly_flow.fn()
    assert monthly.order == ["label", "score", "write", "push", "train"]
    assert monthly.row()["retrained"] and monthly.row()["promoted"]


def test_monthly_warns_and_continues_without_credentials(monthly, caplog):
    monthly.set_push(None)
    monthly.set_score(0.5)
    with caplog.at_level(logging.WARNING, logger="tes"):
        pipeline.monthly_flow.fn()
    assert "kredensial azure kosong" in caplog.text
    assert monthly.order == ["label", "score", "write", "push", "train"]


def test_monthly_push_failure_cancels_retrain_but_keeps_score(monthly):
    monthly.set_push(RuntimeError("push gagal"))
    monthly.set_score(0.5)
    with pytest.raises(RuntimeError, match="push gagal"):
        pipeline.monthly_flow.fn()
    assert monthly.order == ["label", "score", "write", "push"]
    row = monthly.row()
    assert row["macro_f1_on_new"] == 0.5 and not row["retrained"] and not row["promoted"]
