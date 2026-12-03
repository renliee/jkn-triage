import hashlib
import json
import logging
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from .config import ROOT, categories, load_config, path
from .model import build_model, keyword_baseline
from .validate import labels_schema

log = logging.getLogger(__name__)

TEST_SPLITS = ("test_llm_ids.csv", "test_human_ids.csv")


def split_files() -> list[Path]:
    return [path("splits") / name for name in TEST_SPLITS]


def held_out_ids() -> set:
    return set().union(*(set(pd.read_csv(f)["review_id"].astype(str)) for f in split_files()))


def md5(file: Path) -> str:
    return hashlib.md5(file.read_bytes()).hexdigest()


def data_tags() -> dict:
    files = [path("labels"), *split_files()]
    return {f"data_md5_{f.stem}": md5(f) for f in files}


def load_training_data() -> pd.DataFrame:
    reviews = pd.read_parquet(path("raw"))
    labels = labels_schema(categories()).validate(pd.read_parquet(path("labels")))
    held_out = labels["review_id"].isin(held_out_ids())
    log.info("label dibuang karena masuk set ujian: %d dari %d", held_out.sum(), len(labels))
    df = reviews.merge(labels.loc[~held_out, ["review_id", "label"]], on="review_id")
    return df.dropna(subset=["text"]).sort_values("at").reset_index(drop=True)


def time_split(df: pd.DataFrame, test_fraction: float):
    cut = int(len(df) * (1 - test_fraction))
    return df.iloc[:cut], df.iloc[cut:]


def evaluate(y_true, y_pred) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def score_test_llm(model) -> dict:
    labels = pd.read_parquet(path("test_llm"))[["review_id", "label"]]
    df = labels.merge(pd.read_parquet(path("raw"))[["review_id", "text"]], on="review_id")
    if len(df) != len(labels):
        raise ValueError(f"hanya {len(df)} dari {len(labels)} review test_llm yang ada di data mentah")
    return evaluate(df["label"], model.predict(df["text"])) | {"n": len(df)}


def tune(train: pd.DataFrame, cfg: dict):
    search = GridSearchCV(
        build_model(cfg["train"]["random_state"]),
        {"clf__C": cfg["train"]["grid_C"]},
        scoring="f1_macro",
        cv=TimeSeriesSplit(n_splits=cfg["train"]["cv_folds"]),
    )
    search.fit(train["text"], train["label"])
    cv = pd.DataFrame(search.cv_results_)[["param_clf__C", "mean_test_score", "std_test_score"]]
    return search.best_estimator_, search.best_params_, cv


def champion_paths():
    d = ROOT / load_config()["paths"]["models"]
    d.mkdir(parents=True, exist_ok=True)
    return d / "champion.joblib", d / "champion.json"


def train_and_maybe_promote(reason: str = "manual") -> dict:
    cfg = load_config()
    train, test = time_split(load_training_data(), cfg["train"]["test_fraction"])
    log.info("train %d, test %d (test mulai %s)", len(train), len(test), test["at"].min())

    model, best_params, cv = tune(train, cfg)
    log.info("C terbaik dari tuning: %s", best_params)
    cand = evaluate(test["label"], model.predict(test["text"]))
    base = evaluate(test["label"], keyword_baseline(test["text"]))
    test_llm = score_test_llm(model)

    champ_model_path, champ_meta_path = champion_paths()
    champ = None
    if champ_model_path.exists():
        champ = evaluate(test["label"], joblib.load(champ_model_path).predict(test["text"]))

    beats_baseline = cand["macro_f1"] > base["macro_f1"]
    beats_champion = champ is None or cand["macro_f1"] > champ["macro_f1"]
    promoted = beats_baseline and beats_champion

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("jkn-triage")
    with mlflow.start_run(run_name=f"train-{reason}") as run:
        mlflow.set_tags(data_tags())
        mlflow.log_params(
            {
                "n_train": len(train),
                "n_test": len(test),
                "reason": reason,
                "model": "tfidf_word_char+logreg",
                "labeler": cfg["llm"]["model"],
                "best_C": best_params["clf__C"],
                "grid_C": str(cfg["train"]["grid_C"]),
            }
        )
        mlflow.log_text(cv.to_string(index=False), "tuning_C.txt")
        mlflow.log_metrics({f"cand_{k}": v for k, v in cand.items()})
        mlflow.log_metrics({f"baseline_{k}": v for k, v in base.items()})
        mlflow.log_metrics({f"cand_test_llm_{k}": test_llm[k] for k in ("macro_f1", "accuracy")})
        if champ:
            mlflow.log_metrics({f"champion_{k}": v for k, v in champ.items()})
        mlflow.log_metric("promoted", int(promoted))
        report = classification_report(test["label"], model.predict(test["text"]), zero_division=0)
        mlflow.log_text(report, "classification_report.txt")
        cand_path = champ_model_path.with_name("candidate.joblib")
        joblib.dump(model, cand_path)
        mlflow.log_artifact(str(cand_path))
        run_id = run.info.run_id

    result = {
        "candidate": cand,
        "baseline": base,
        "champion": champ,
        "test_llm": test_llm,
        "promoted": promoted,
        "best_C": best_params["clf__C"],
        "cv": cv.round(3).to_dict(orient="records"),
        "run_id": run_id,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if promoted:
        shutil.copy(cand_path, champ_model_path)
        champ_meta_path.write_text(json.dumps(result, indent=2))
        log.info("model dipromosikan: %s", cand)
    else:
        log.warning("model ditolak, baseline=%s champion=%s kandidat=%s", base, champ, cand)

    metrics_dir = ROOT / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    (metrics_dir / "train.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(train_and_maybe_promote(), indent=2))
