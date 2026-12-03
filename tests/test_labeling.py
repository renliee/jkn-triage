from datetime import datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from jkn_triage import label_llm


class FakeClient:
    def __init__(self, reply: str | None = None, fail: bool = False):
        self.calls = []

        def create(**kw):
            self.calls.append(kw)
            if fail:
                raise RuntimeError("server mati")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
                usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200),
            )

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def settings(**kw):
    return label_llm.llm_settings() | {"batch_size": 20, "price_per_1m": [1.0, 5.0]} | kw


def test_parse_response_drops_invalid_labels_and_ids():
    text = 'ok: [{"id": 1, "label": "akun_login"}, {"id": "2", "label": "ngawur"}, {"id": 9, "label": "layanan"}]'
    assert label_llm.parse_response(text, {"akun_login", "layanan"}, n=2) == {1: "akun_login"}


def test_parse_response_ignores_think_block():
    text = '<think>mungkin [1] atau [2]</think>[{"id": 1, "label": "layanan"}]'
    assert label_llm.parse_response(text, {"layanan"}, n=1) == {1: "layanan"}


def test_label_texts_keeps_order_and_counts_cost():
    client = FakeClient('[{"id": 2, "label": "layanan"}, {"id": 1, "label": "akun_login"}]')
    labels, usage = label_llm.label_texts(["otp tidak masuk", "antrean gagal"], settings(), client)
    assert labels == ["akun_login", "layanan"]
    assert usage["cost_usd"] == round((1000 * 1.0 + 200 * 5.0) / 1e6, 4)


def test_reasoning_model_gets_no_temperature():
    client = FakeClient('[{"id": 1, "label": "layanan"}]')
    label_llm.label_texts(["antrean gagal"], settings(reasoning_effort="low", temperature=None), client)
    assert client.calls[0]["reasoning_effort"] == "low"
    assert "temperature" not in client.calls[0]


def test_local_model_gets_temperature():
    client = FakeClient('[{"id": 1, "label": "layanan"}]')
    label_llm.label_texts(["antrean gagal"], settings(reasoning_effort="none", temperature=0), client)
    assert client.calls[0]["temperature"] == 0


def test_failed_batch_returns_none_instead_of_crashing():
    labels, usage = label_llm.label_texts(["a b c d e"] * 3, settings(), FakeClient(fail=True))
    assert labels == [None, None, None] and usage["failed_batches"] == 1


def test_prompt_contains_all_categories():
    for c in label_llm.categories():
        assert c in label_llm.SYSTEM


def test_labelers_in_config_have_model():
    for name in label_llm.load_config()["labelers"]:
        assert label_llm.llm_settings(name)["model"]


def test_verification_score():
    from scripts.verify_labels import score

    df = pd.DataFrame(
        {
            "label_llm": ["akun_login"] * 8 + ["layanan", None],
            "label_manusia": ["akun_login"] * 8 + ["error_teknis", "layanan"],
        }
    )
    res = score(df)
    assert res["n"] == 10 and res["agreement"] == 0.8 and res["n_missing"] == 1


def test_compare_labelers_with_fake_clients(monkeypatch):
    from scripts import compare_labelers

    monkeypatch.setattr(compare_labelers, "log_usage", lambda *a, **k: None)

    df = pd.DataFrame(
        {
            "review_id": ["a", "b"],
            "text": ["otp tidak masuk", "antrean gagal"],
            "label_manusia": ["akun_login", "layanan"],
        }
    )
    good = FakeClient('[{"id": 1, "label": "akun_login"}, {"id": 2, "label": "layanan"}]')
    table, preds = compare_labelers.compare(df, ["terra_low"], client_for=lambda s: good)
    assert table.loc[0, "agreement"] == 1.0
    assert list(preds["terra_low"]) == ["akun_login", "layanan"]


def _reviews(n_days: int, per_day: int, now: datetime) -> pd.DataFrame:
    rows = []
    for d in range(n_days):
        for k in range(per_day):
            rows.append(
                {
                    "review_id": f"r{d}_{k}",
                    "at": now - timedelta(days=d, hours=k % 20),
                    "text": "kode otp tidak masuk lagi" if k % 7 else "jelek",
                }
            )
    return pd.DataFrame(rows)


def test_monthly_sample_only_last_30_days_and_unlabeled():
    now = datetime(2026, 12, 1, 1, 0)
    reviews = _reviews(90, 20, now)
    labeled = set(reviews[reviews["at"] >= now - timedelta(days=30)]["review_id"].iloc[::3])
    pick = label_llm.pick_for_labeling(reviews, labeled, 300, window_days=30, now=now)
    assert len(pick) == 300
    assert pick["at"].min() >= now - timedelta(days=30)
    assert not set(pick["review_id"]) & labeled
    days = (now - pick["at"]).dt.days
    assert days.max() >= 25 and days.min() <= 4


def test_monthly_sample_keeps_short_reviews_in_natural_share():
    now = datetime(2026, 12, 1, 1, 0)
    reviews = _reviews(90, 20, now)
    recent = reviews[reviews["at"] >= now - timedelta(days=30)]
    pick = label_llm.pick_for_labeling(reviews, set(), 300, window_days=30, now=now)
    share = (pick["text"] == "jelek").mean()
    assert abs(share - (recent["text"] == "jelek").mean()) < 0.06


def test_monthly_sample_is_reproducible():
    now = datetime(2026, 12, 1, 1, 0)
    reviews = _reviews(90, 20, now)
    a, b = (label_llm.pick_for_labeling(reviews, set(), 300, window_days=30, now=now) for _ in range(2))
    assert list(a["review_id"]) == list(b["review_id"])


def test_monthly_sample_skips_empty_text():
    now = datetime(2026, 12, 1, 1, 0)
    reviews = pd.DataFrame({"review_id": list("abcd"), "at": [now] * 4, "text": ["ok", "", "  ", None]})
    pick = label_llm.pick_for_labeling(reviews, set(), 300, window_days=30, now=now)
    assert list(pick["review_id"]) == ["a"]


def test_initial_sample_still_from_all_data_with_min_words():
    now = datetime(2026, 12, 1, 1, 0)
    reviews = _reviews(90, 20, now)
    pick = label_llm.pick_for_labeling(reviews, set(), 300)
    assert (now - pick["at"]).dt.days.max() > 30
    assert (pick["text"].str.split().str.len() >= 5).all()


def test_export_refuses_to_overwrite_existing_file(tmp_path):
    from scripts.verify_labels import export

    out = tmp_path / "verifikasi.csv"
    out.write_text("label manusia")
    with pytest.raises(SystemExit, match="sudah ada"):
        export(str(out))
    assert out.read_text() == "label manusia"
