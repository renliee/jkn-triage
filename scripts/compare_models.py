import json
import logging
import time

import joblib
import mlflow
import pandas as pd
import torch
import wandb
from sklearn.metrics import classification_report

from jkn_triage.config import ROOT, load_config, path
from jkn_triage.model import build_model
from jkn_triage.train import tune
from scripts import exp_data, sweep_indobert, sweep_mlp

OUT = ROOT / "metrics" / "model_comparison.csv"
CHAMPION = ROOT / "models" / "champion.joblib"
EXPERIMENT = "jkn-triage-eksperimen"
log = logging.getLogger(__name__)


def best_config(name: str, defaults: dict) -> tuple[dict, str, float]:
    s = json.loads(sweep_mlp.SWEEP_LOG.read_text())[name]
    best = wandb.Api().sweep(f"{s['entity']}/{s['project']}/{s['id']}").best_run()
    return {k: best.config[k] for k in defaults}, best.id, float(best.summary["val_macro_f1"])


def production_train_portion() -> pd.DataFrame:
    raw = pd.read_parquet(path("raw"))[["review_id", "at", "text"]]
    labels = pd.read_parquet(path("labels"))
    df = raw.merge(labels.loc[labels["batch"] == 1, ["review_id", "label"]], on="review_id")
    df = df.dropna(subset=["text"]).sort_values("at").reset_index(drop=True)
    return df.iloc[: int(len(df) * (1 - load_config()["train"]["test_fraction"]))]


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, round(time.perf_counter() - t0, 2)


def predict_seconds(predict, texts: list[str]) -> float:
    predict(texts[:50])
    return timed(lambda: predict(texts))[1]


def evaluate(name: str, predict, tests: dict, notes: dict) -> list[dict]:
    rows = []
    for test_name, df in tests.items():
        pred = predict(df["text"])
        mlflow.log_text(classification_report(df["label"], pred, zero_division=0), f"report_{test_name}.txt")
        for r in exp_data.subset_scores(df["text"], df["label"], pred):
            rows.append({"model": name, "test_set": test_name} | r | {"note": notes.get(test_name, "")})
            if r["n"]:
                mlflow.log_metrics({f"{test_name}_{r['subset']}_{k}": r[k] for k in ("macro_f1", "accuracy")})
    return rows


def main():
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    train, dropped = exp_data.load_train()
    tests = exp_data.load_test_sets()
    timing_texts = pd.read_parquet(path("raw"))["text"].sample(1000, random_state=exp_data.SEED).astype(str).tolist()
    log.info("data latih %d, dibuang %s", len(train), dropped)

    prod = production_train_portion()
    leaked = int(tests["test_human"]["review_id"].isin(prod["review_id"]).sum())
    human_note = f"{leaked} dari {len(tests['test_human'])} review ujian manusia ada di data latih model ini"

    models = []
    champion = joblib.load(CHAMPION)
    c_prod = champion.named_steps["clf"].C
    _, t0 = timed(lambda: build_model(exp_data.SEED, C=c_prod).fit(prod["text"], prod["label"]))
    models.append(
        (
            "0_produksi_tfidf_logreg",
            champion.predict,
            len(prod),
            t0,
            "cpu",
            {"C": c_prod},
            {"test_human": human_note},
            "models/champion.joblib apa adanya, waktu training diukur ulang",
        )
    )

    lr, _, _ = tune(train, load_config())
    c1 = lr.named_steps["clf"].C
    lr, t1 = timed(lambda: build_model(exp_data.SEED, C=c1).fit(train["text"], train["label"]))
    models.append(("1_tfidf_logreg_4000", lr.predict, len(train), t1, "cpu", {"C": c1}, {}, "C dipilih GridSearchCV"))

    for name, sweep, mod in (("2_tfidf_mlp", "mlp", sweep_mlp), ("3_indobert_lite", "indobert", sweep_indobert)):
        cfg, run_id, val_f1 = best_config(sweep, mod.DEFAULTS)
        clf, t = timed(lambda m=mod, c=cfg: m.fit(train, c))
        torch.cuda.empty_cache()
        clf.to("cpu")
        cfg = cfg | {"wandb_run": run_id, "val_macro_f1": val_f1}
        desc = "konfigurasi terbaik sweep, dilatih ulang di seluruh data latih"
        models.append((name, clf.predict, len(train), t, mod.DEVICE, cfg, {}, desc))

    rows = []
    for name, predict, n_train, t_train, device, cfg, notes, desc in models:
        with mlflow.start_run(run_name=name):
            pred_s = predict_seconds(predict, timing_texts)
            info = {
                "n_train": n_train,
                "train_seconds": t_train,
                "train_device": device,
                "predict_seconds_per_1000_cpu": pred_s,
                "config": json.dumps(cfg),
            }
            mlflow.log_params(
                {
                    "model": name,
                    "n_train": n_train,
                    "train_device": device,
                    "desc": desc,
                    "dropped_ids": json.dumps(dropped),
                    **{f"cfg_{k}": v for k, v in cfg.items()},
                }
            )
            mlflow.log_metrics({"train_seconds": t_train, "predict_seconds_per_1000_cpu": pred_s})
            rows += [r | info for r in evaluate(name, predict, tests, notes)]
            log.info("%s selesai, training %.1fs, prediksi 1000 review %.2fs", name, t_train, pred_s)

    out = pd.DataFrame(rows)
    out.round(4).to_csv(OUT, index=False)
    with mlflow.start_run(run_name="ringkasan"):
        mlflow.log_artifact(str(OUT))
    print(out[["model", "test_set", "subset", "n", "macro_f1", "accuracy"]].round(3).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
