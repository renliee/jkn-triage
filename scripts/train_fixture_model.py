import sys
from pathlib import Path

import joblib
import pandas as pd

from jkn_triage.config import SEED_NAME_TO_LABEL
from jkn_triage.model import build_model

out = Path(sys.argv[1] if len(sys.argv) > 1 else "models/champion.joblib")
out.parent.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(Path(__file__).parents[1] / "tests" / "fixtures" / "seed_labels.csv")
joblib.dump(build_model().fit(df["text"], df["kategori"].map(SEED_NAME_TO_LABEL)), out)
print(f"model tersimpan di {out}")
