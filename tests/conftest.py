from pathlib import Path

import pandas as pd
import pytest

from jkn_triage.config import SEED_NAME_TO_LABEL

FIXTURE = Path(__file__).parent / "fixtures" / "seed_labels.csv"


@pytest.fixture(scope="session")
def seed_df() -> pd.DataFrame:
    df = pd.read_csv(FIXTURE)
    df["label"] = df["kategori"].map(SEED_NAME_TO_LABEL)
    df["at"] = pd.to_datetime(df["at"])
    return df
