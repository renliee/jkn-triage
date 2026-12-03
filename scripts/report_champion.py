import json

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from jkn_triage.config import ROOT, categories, load_config
from jkn_triage.train import champion_paths, load_training_data, time_split


def build_report(model, test: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    cats = categories()
    pred = model.predict(test["text"])
    rep = classification_report(test["label"], pred, labels=cats, output_dict=True, zero_division=0)
    cm = pd.DataFrame(
        confusion_matrix(test["label"], pred, labels=cats),
        index=[f"asli:{c}" for c in cats],
        columns=[f"prediksi:{c}" for c in cats],
    )
    return rep, cm


if __name__ == "__main__":
    _, test = time_split(load_training_data(), load_config()["train"]["test_fraction"])
    rep, cm = build_report(joblib.load(champion_paths()[0]), test)
    out = ROOT / "metrics"
    (out / "champion_report.json").write_text(json.dumps(rep, indent=2))
    cm.to_csv(out / "champion_confusion.csv")
    print(f"data uji: {len(test)} review, mulai {test['at'].min()}")
    print(pd.DataFrame(rep).T.round(3).to_string())
    print(cm.to_string())
