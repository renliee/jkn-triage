import argparse
import json
import logging
import os
import random

import numpy as np
import torch
import wandb
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from jkn_triage.config import ROOT, categories
from jkn_triage.model import build_model
from scripts import exp_data

SWEEP_FILE = ROOT / "sweeps" / "mlp.yaml"
SWEEP_LOG = ROOT / "metrics" / "sweeps.json"
DEFAULTS = {"learning_rate": 0.001, "hidden_size": 256, "dropout": 0.2, "epochs": 5, "batch_size": 64}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed: int = exp_data.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: int, dropout: float, n_out: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


class MLPClassifier:
    def __init__(self, vec, net: MLP, device: str = DEVICE):
        self.vec, self.net, self.device = vec, net, device

    def to(self, device: str):
        self.net.to(device)
        self.device = device
        return self

    def logits(self, texts, batch: int = 512) -> torch.Tensor:
        X = self.vec.transform(list(texts))
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, X.shape[0], batch):
                xb = torch.from_numpy(X[i : i + batch].toarray()).float().to(self.device)
                out.append(self.net(xb).cpu())
        return torch.cat(out)

    def predict(self, texts) -> np.ndarray:
        return np.array(categories())[self.logits(texts).argmax(1).numpy()]


def label_ids(labels) -> torch.Tensor:
    idx = {c: i for i, c in enumerate(categories())}
    return torch.tensor([idx[lab] for lab in labels])


def val_metrics(clf, val, loss_fn) -> dict:
    logits = clf.logits(val["text"])
    y = label_ids(val["label"])
    pred = np.array(categories())[logits.argmax(1).numpy()]
    return {
        "val_loss": float(loss_fn(logits.to(DEVICE), y.to(DEVICE))),
        "val_macro_f1": float(f1_score(val["label"], pred, average="macro", zero_division=0)),
        "val_accuracy": float(accuracy_score(val["label"], pred)),
    }


def fit(train, cfg: dict, val=None, on_epoch=None) -> MLPClassifier:
    seed_all()
    vec = build_model().named_steps["features"].fit(train["text"])
    X, y = vec.transform(train["text"]), label_ids(train["label"])
    net = MLP(X.shape[1], int(cfg["hidden_size"]), float(cfg["dropout"]), len(categories())).to(DEVICE)
    clf = MLPClassifier(vec, net)
    weight = torch.tensor(exp_data.class_weights(train["label"]), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["learning_rate"]))
    gen = torch.Generator().manual_seed(exp_data.SEED)
    bs = int(cfg["batch_size"])
    for epoch in range(1, int(cfg["epochs"]) + 1):
        net.train()
        total = 0.0
        for idx in torch.randperm(X.shape[0], generator=gen).split(bs):
            xb = torch.from_numpy(X[idx.numpy()].toarray()).float().to(DEVICE)
            loss = loss_fn(net(xb), y[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if on_epoch:
            metrics = {"train_loss": total / X.shape[0]}
            if val is not None:
                metrics |= val_metrics(clf, val, loss_fn)
            on_epoch(epoch, metrics)
    return clf


def epoch_logger(run):
    def on_epoch(epoch: int, metrics: dict):
        run.log(metrics | {"epoch": epoch}, step=epoch)
        logging.info("epoch %d %s", epoch, {k: round(v, 4) for k, v in metrics.items()})

    return on_epoch


def sweep_run():
    with wandb.init(config=DEFAULTS) as run:
        train, val = exp_data.split_val(exp_data.load_train()[0])
        run.config.update({"n_train": len(train), "n_val": len(val), "device": DEVICE}, allow_val_change=True)
        fit(train, dict(run.config), val, on_epoch=epoch_logger(run))


def save_sweep(name: str, sweep_id: str):
    api = wandb.Api()
    entity = api.default_entity
    url = api.sweep(f"{entity}/{exp_data.PROJECT}/{sweep_id}").url
    log = json.loads(SWEEP_LOG.read_text()) if SWEEP_LOG.exists() else {}
    log[name] = {"id": sweep_id, "entity": entity, "project": exp_data.PROJECT, "url": url}
    SWEEP_LOG.write_text(json.dumps(log, indent=2) + "\n")
    print(log[name]["url"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="satu run 2 epoch tanpa kirim ke wandb")
    args = ap.parse_args()
    if args.smoke:
        os.environ["WANDB_MODE"] = "disabled"
        DEFAULTS["epochs"] = 2
        sweep_run()
        return
    sweep_id = wandb.sweep(yaml.safe_load(SWEEP_FILE.read_text()), project=exp_data.PROJECT)
    wandb.agent(sweep_id, sweep_run, project=exp_data.PROJECT)
    save_sweep("mlp", sweep_id)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
