import argparse
import logging
import math
import os

import numpy as np
import torch
import wandb
import yaml
from torch import nn
from transformers import AutoModelForSequenceClassification, BertTokenizer, get_linear_schedule_with_warmup

from jkn_triage.config import ROOT, categories
from scripts import exp_data
from scripts.sweep_mlp import DEVICE, epoch_logger, label_ids, save_sweep, seed_all, val_metrics

MODEL_NAME = "indobenchmark/indobert-lite-base-p1"
MAX_LEN = 128
SWEEP_FILE = ROOT / "sweeps" / "indobert.yaml"
DEFAULTS = {"learning_rate": 3e-5, "batch_size": 32, "weight_decay": 0.01, "warmup_ratio": 0.1, "epochs": 3}


class BertClassifier:
    def __init__(self, tok, net, device: str = DEVICE):
        self.tok, self.net, self.device = tok, net, device

    def to(self, device: str):
        self.net.to(device)
        self.device = device
        return self

    def encode(self, texts) -> dict:
        return self.tok(list(map(str, texts)), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")

    def logits(self, texts, batch: int = 64) -> torch.Tensor:
        texts = list(texts)
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = {k: v.to(self.device) for k, v in self.encode(texts[i : i + batch]).items()}
                out.append(self.net(**enc).logits.float().cpu())
        return torch.cat(out)

    def predict(self, texts) -> np.ndarray:
        return np.array(categories())[self.logits(texts).argmax(1).numpy()]


def fit(train, cfg: dict, val=None, on_epoch=None) -> BertClassifier:
    seed_all()
    tok = BertTokenizer.from_pretrained(MODEL_NAME)
    net = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(categories())).to(DEVICE)
    clf = BertClassifier(tok, net)
    texts, y = train["text"].astype(str).tolist(), label_ids(train["label"])
    weight = torch.tensor(exp_data.class_weights(train["label"]), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(net.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    bs = int(cfg["batch_size"])
    steps = int(cfg["epochs"]) * math.ceil(len(texts) / bs)
    sched = get_linear_schedule_with_warmup(opt, int(float(cfg["warmup_ratio"]) * steps), steps)
    gen = torch.Generator().manual_seed(exp_data.SEED)
    for epoch in range(1, int(cfg["epochs"]) + 1):
        net.train()
        total = 0.0
        for idx in torch.randperm(len(texts), generator=gen).split(bs):
            enc = {k: v.to(DEVICE) for k, v in clf.encode([texts[i] for i in idx]).items()}
            loss = loss_fn(net(**enc).logits, y[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        if on_epoch:
            metrics = {"train_loss": total / len(texts)}
            if val is not None:
                metrics |= val_metrics(clf, val, loss_fn)
            on_epoch(epoch, metrics)
    return clf


def sweep_run():
    with wandb.init(config=DEFAULTS) as run:
        train, val = exp_data.split_val(exp_data.load_train()[0])
        run.config.update(
            {"n_train": len(train), "n_val": len(val), "device": DEVICE, "model_name": MODEL_NAME, "max_len": MAX_LEN},
            allow_val_change=True,
        )
        fit(train, dict(run.config), val, on_epoch=epoch_logger(run))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="satu run 2 epoch tanpa kirim ke wandb")
    args = ap.parse_args()
    if args.smoke:
        os.environ["WANDB_MODE"] = "disabled"
        DEFAULTS["epochs"] = 2
        sweep_run()
        return
    sweep_id = wandb.sweep(yaml.safe_load(SWEEP_FILE.read_text()), project=exp_data.PROJECT)
    wandb.agent(sweep_id, sweep_run, project=exp_data.PROJECT, count=args.count)
    save_sweep("indobert", sweep_id)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
