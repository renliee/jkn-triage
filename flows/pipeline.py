import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml
from prefect import flow, get_run_logger, serve, task
from prefect.schedules import Cron

from jkn_triage import ingest, label_llm, monitor, train
from jkn_triage.config import ROOT, load_config, path
from jkn_triage.validate import validate_reviews


@task(retries=2, retry_delay_seconds=60)
def ingest_task(days: int) -> pd.DataFrame:
    cfg = load_config()
    since = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=days)
    new = ingest.fetch_reviews(cfg["app_id"], since, lang=cfg["lang"], country=cfg["country"])
    validate_reviews(new)
    ingest.merge_save(new)
    return new


AZURE_CREDS = ("AZURE_STORAGE_SAS_TOKEN", "AZURE_STORAGE_KEY", "AZURE_STORAGE_CONNECTION_STRING")


def push_data(run=subprocess.run) -> dict | None:
    if not any(os.environ.get(k) for k in AZURE_CREDS):
        return None
    targets = [str(path("raw")), str(path("labels"))]
    run(["dvc", "add", *targets], cwd=ROOT, check=True)
    run(["dvc", "push", *targets], cwd=ROOT, check=True)
    return {Path(t).name: yaml.safe_load(Path(t + ".dvc").read_text())["outs"][0]["md5"] for t in targets}


@task(retries=2, retry_delay_seconds=60)
def push_data_task() -> dict | None:
    return push_data()


@task
def predict_and_monitor(week_start: pd.Timestamp) -> dict | None:
    model, _ = monitor.load_champion()
    raw = pd.read_parquet(path("raw"))
    p = path("predictions")
    allp, n_new = monitor.predict_missing(model, raw, pd.read_parquet(p) if p.exists() else None)
    if n_new == 0:
        return None
    allp.to_parquet(p, index=False)

    row = monitor.weekly_stats(model, allp, raw[["at", "text"]], week_start)
    monitor.write_row("monitoring_weekly", row)
    monitor.urgency_ranking(allp, week_start).to_sql(
        "urgency_ranking", monitor.engine(), if_exists="append", index=False
    )
    monitor.rising_terms(raw[["at", "text"]], week_start).to_sql(
        "rising_terms", monitor.engine(), if_exists="append", index=False
    )
    return row


@flow(name="weekly")
def weekly_flow():
    log = get_run_logger()
    today = pd.Timestamp.now(tz=None).normalize()
    week_start = today - pd.Timedelta(days=today.dayofweek + 7)
    ingest_task(days=9)
    row = predict_and_monitor(week_start)
    if row is None:
        log.warning("tidak ada review yang belum diprediksi")
        return
    if row["spike_alert"]:
        log.warning("lonjakan minggu %s: %s", row["week_start"], row["spikes"])
    if row["drift_alert"]:
        log.warning("drift: psi_4w=%s oov=%.3f, evaluasi bulanan dijalankan", row["psi_4w"], row["oov_rate"])
        monthly_flow(reason="drift_alert")


@flow(name="monthly")
def monthly_flow(reason: str = "scheduled"):
    log = get_run_logger()
    cfg = load_config()
    reviews = pd.read_parquet(path("raw"))
    before = set(pd.read_parquet(path("labels"))["review_id"]) if path("labels").exists() else set()
    rt = cfg["retrain"]
    labels = label_llm.label_reviews(reviews, rt["monthly_label_sample"], window_days=rt["monthly_window_days"])

    fresh = reviews.merge(labels[~labels["review_id"].isin(before)][["review_id", "label"]], on="review_id")
    model, meta = monitor.load_champion()
    score = monitor.score_on_labels(model, fresh) if len(fresh) else {"macro_f1": None, "accuracy": None}
    retrain = score["macro_f1"] is not None and monitor.needs_retrain(score["macro_f1"], meta)
    log.info("skor pada %d label baru: %s, acuan: %s, retrain=%s", len(fresh), score, meta.get("test_llm"), retrain)

    date = datetime.now(UTC).isoformat(timespec="seconds")
    monitor.write_row(
        "monitoring_monthly",
        {
            "date": date,
            "reason": reason,
            "n_new_labels": len(fresh),
            "macro_f1_on_new": score["macro_f1"],
            "retrain_threshold": monitor.retrain_threshold(meta),
            "retrained": False,
            "promoted": False,
        },
    )

    versions = push_data_task()
    if versions is None:
        log.warning("kredensial azure kosong, data mentah dan label tidak di-push ke remote dvc")
    else:
        log.info("versi data di remote dvc: %s", versions)

    if retrain or reason == "force":
        result = train.train_and_maybe_promote(reason=reason)
        monitor.mark_retrained(date, reason, bool(result["promoted"]))


def deployments():
    sched = load_config()["schedule"]
    tz = sched["timezone"]
    return [
        weekly_flow.to_deployment(name="weekly", schedules=[Cron(sched["weekly"], timezone=tz)]),
        monthly_flow.to_deployment(name="monthly", schedules=[Cron(sched["monthly"], timezone=tz)]),
    ]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "weekly"
    if cmd == "weekly":
        weekly_flow()
    elif cmd == "monthly":
        monthly_flow()
    elif cmd == "force-retrain":
        monthly_flow(reason="force")
    elif cmd == "serve":
        serve(*deployments())
