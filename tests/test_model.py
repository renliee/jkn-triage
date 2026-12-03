import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from jkn_triage.config import categories
from jkn_triage.model import build_model, keyword_baseline
from jkn_triage.monitor import needs_retrain, psi, retrain_threshold, rising_terms, urgency_ranking


def test_model_beats_keyword_baseline(seed_df):
    X, y = seed_df["text"], seed_df["label"]
    pred = cross_val_predict(build_model(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    model_f1 = f1_score(y, pred, average="macro")
    base_f1 = f1_score(y, keyword_baseline(X), average="macro")
    assert model_f1 > base_f1, f"model {model_f1:.3f} <= baseline {base_f1:.3f}"


def test_psi_zero_for_same_distribution():
    s = pd.Series({"akun_login": 0.5, "layanan": 0.5})
    assert psi(s, s) < 1e-6


def test_psi_detects_shift():
    a = pd.Series({"akun_login": 0.5, "error_teknis": 0.2, "layanan": 0.3})
    b = pd.Series({"akun_login": 0.1, "error_teknis": 0.8, "layanan": 0.1})
    assert psi(a, b) > 0.2


def test_urgency_ranks_fast_growing_problem_first():
    rows = (
        [("error_teknis", "2026-09-16")] * 40
        + [("error_teknis", "2026-09-09")] * 10
        + [("akun_login", "2026-09-16")] * 20
        + [("akun_login", "2026-09-09")] * 20
    )
    df = pd.DataFrame({"pred": [r[0] for r in rows], "at": pd.to_datetime([r[1] for r in rows]), "thumbs_up": 0})
    rank = urgency_ranking(df, "2026-09-14")
    assert rank.loc[0, "category"] == "error_teknis"
    assert rank.loc[0, "urgency"] == round(40 * 41 / 11, 1)


def test_needs_retrain_rule():
    meta = {"candidate": {"macro_f1": 0.80}, "test_llm": {"macro_f1": 0.85}}
    assert abs(retrain_threshold(meta) - 0.80) < 1e-9 and retrain_threshold({}) is None
    assert needs_retrain(0.79, meta)
    assert not needs_retrain(0.81, meta)
    assert needs_retrain(0.90, {"candidate": {"macro_f1": 0.80}})


def _history(counts_by_week: dict) -> pd.DataFrame:
    rows = []
    for week, counts in counts_by_week.items():
        for cat, n in counts.items():
            rows += [{"at": pd.Timestamp(week) + pd.Timedelta(days=2), "pred": cat, "confidence": 0.9, "score": 1}] * n
    return pd.DataFrame(rows)


def test_weekly_spike_alarm(seed_df):
    from jkn_triage.monitor import weekly_stats

    model = build_model().fit(seed_df["text"], seed_df["label"])
    weeks = pd.date_range("2026-07-06", periods=8, freq="W-MON")
    normal = {w: {"error_teknis": 60 + i % 3, "akun_login": 120} for i, w in enumerate(weeks)}
    target = pd.Timestamp("2026-08-31")
    texts = pd.DataFrame({"at": [target], "text": ["aplikasi error"]})
    spike = normal | {target: {"error_teknis": 250, "akun_login": 120}}
    row = weekly_stats(model, _history(spike), texts, target)
    assert row["spike_alert"] and "error_teknis" in row["spikes"]
    quiet = normal | {target: {"error_teknis": 65, "akun_login": 125}}
    assert not weekly_stats(model, _history(quiet), texts, target)["spike_alert"]


def test_rising_terms_finds_new_topic():
    old = [("2026-08-05", "otp tidak masuk masuk akun"), ("2026-08-12", "antrean poli gagal")] * 20
    new = [("2026-09-02", "pembayaran autodebet gagal terus")] * 12 + [("2026-09-03", "otp tidak masuk")] * 10
    texts = pd.DataFrame(old + new, columns=["at", "text"]).assign(at=lambda d: pd.to_datetime(d["at"]))
    terms = rising_terms(texts, "2026-08-31", top=3, min_count=5)
    assert set(terms["term"]) >= {"autodebet", "pembayaran"}
    assert "otp" not in set(terms["term"].head(2))


def test_build_report_covers_all_categories(seed_df):
    from scripts.report_champion import build_report

    cut = len(seed_df) // 2
    model = build_model().fit(seed_df["text"].iloc[:cut], seed_df["label"].iloc[:cut])
    rep, cm = build_report(model, seed_df.iloc[cut:])
    assert set(categories()) <= set(rep)
    assert cm.shape == (5, 5)
    assert int(cm.to_numpy().sum()) == len(seed_df) - cut
