import json
import re
from pathlib import Path

import pytest

from jkn_triage.config import categories

ROOT = Path(__file__).parents[1]
DASHBOARDS = sorted((ROOT / "monitoring" / "grafana" / "dashboards").glob("*.json"))
INIT_SQL = (ROOT / "monitoring" / "postgres-init" / "01_tables.sql").read_text()
KNOWN_UIDS = {"prometheus", "monitoring-db"}


def sql_columns(table: str) -> set[str]:
    body = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", INIT_SQL, re.S).group(1)
    return {line.split()[0] for line in body.strip().splitlines()}


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda p: p.name)
def test_dashboard_datasources_dan_judul(path):
    d = json.loads(path.read_text())
    assert d["uid"] and d["title"]
    for p in d["panels"]:
        for t in p.get("targets", []):
            assert t["datasource"]["uid"] in KNOWN_UIDS
    if path.name.startswith("replay"):
        assert d["title"].startswith("REPLAY")
        assert all(p["title"].startswith("REPLAY") for p in d["panels"] if p["type"] != "text")


def test_ada_dua_dashboard():
    assert {p.name for p in DASHBOARDS} == {"live.json", "replay.json"}


def test_kolom_tabel_live_sesuai_keluaran_monitor():
    cols = sql_columns("monitoring_weekly")
    assert {f"n_{c}" for c in categories()} <= cols
    for name in ("psi_4w", "oov_rate", "oov_rate_ref", "low_conf_share", "spikes", "spike_alert", "drift_alert"):
        assert name in cols
    assert sql_columns("urgency_ranking") >= {"week_start", "category", "affected_users", "growth", "urgency"}
    assert sql_columns("rising_terms") >= {"week_start", "term", "n_this_week", "share_this_week", "share_ref", "lift"}


def test_tabel_replay_sama_dengan_tabel_live():
    for live, replay in [
        ("monitoring_weekly", "replay_weekly"),
        ("urgency_ranking", "replay_urgency"),
        ("rising_terms", "replay_terms"),
    ]:
        assert sql_columns(live) == sql_columns(replay)


def test_panel_bulanan_pakai_kolom_yang_ada_dan_aman_saat_kosong():
    d = json.loads((ROOT / "monitoring" / "grafana" / "dashboards" / "live.json").read_text())
    panels = [p for p in d["panels"] if any("monitoring_monthly" in t.get("rawSql", "") for t in p.get("targets", []))]
    assert {p["type"] for p in panels} == {"timeseries", "stat", "table"}
    assert all(p["fieldConfig"]["defaults"]["noValue"] == "belum ada data" for p in panels)
    sql = " ".join(p["targets"][0]["rawSql"] for p in panels)
    for col in ("date", "reason", "n_new_labels", "macro_f1_on_new", "retrain_threshold", "retrained", "promoted"):
        assert col in sql and col in sql_columns("monitoring_monthly")
    ids = [p["id"] for p in d["panels"]]
    assert len(ids) == len(set(ids))
