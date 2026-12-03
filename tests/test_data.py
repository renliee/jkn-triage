import pandas as pd
import pytest
from pandera.errors import SchemaError

from jkn_triage.pii import contains_pii, mask
from jkn_triage.validate import validate_reviews


@pytest.mark.parametrize(
    "raw",
    [
        "nik saya 3174012345678901 tidak terdaftar",
        "hubungi 081234567890 tolong",
        "email saya budi.santoso@gmail.com",
        "no kartu 0001 2345 6789 012",
    ],
)
def test_mask_removes_personal_data(raw):
    assert not contains_pii(mask(raw))


def test_mask_keeps_normal_text():
    assert mask("antrean poli gigi gagal terus") == "antrean poli gigi gagal terus"


def _reviews(text="aplikasi error terus"):
    return pd.DataFrame(
        {"review_id": ["a1"], "at": [pd.Timestamp("2026-11-01")], "score": [1], "text": [text], "thumbs_up": [0]}
    )


def test_validate_accepts_clean_data():
    assert len(validate_reviews(_reviews())) == 1


def test_validate_rejects_unmasked_nik():
    with pytest.raises(ValueError):
        validate_reviews(_reviews("nik saya 3174012345678901"))


def test_validate_rejects_bad_score():
    df = _reviews()
    df["score"] = 9
    with pytest.raises(SchemaError):
        validate_reviews(df)
