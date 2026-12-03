import logging
import sys

import pandas as pd

from jkn_triage.config import ROOT
from jkn_triage.label_llm import label_texts, llm_settings, log_usage, make_client
from scripts.verify_labels import human_rows, score

log = logging.getLogger(__name__)


def compare(df: pd.DataFrame, names: list[str], client_for=make_client) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = human_rows(df)
    preds = df[["review_id", "text", "label_manusia"]].copy()
    rows = []
    for name in names:
        s = llm_settings(name)
        try:
            labels, usage = label_texts(df["text"].astype(str).tolist(), s, client_for(s))
        except Exception as e:
            log.error("labeler %s gagal total: %s", name, e)
            rows.append({"labeler": name, "model": s["model"], "error": str(e)})
            continue
        log_usage(s, len(df), usage, "comparison")
        preds[name] = labels
        res = score(df.assign(label_llm=labels))
        per_review = usage["cost_usd"] / max(len(df), 1)
        rows.append(
            {
                "labeler": name,
                "model": s["model"],
                "reasoning_effort": s.get("reasoning_effort"),
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()},
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
                "cost_usd": usage["cost_usd"],
                "cost_per_2000_usd": round(per_review * 2000, 3),
                "seconds": usage["seconds"],
                "failed_batches": usage["failed_batches"],
            }
        )
    return pd.DataFrame(rows), preds


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    table, preds = compare(pd.read_csv(sys.argv[1]), sys.argv[2:])
    out = ROOT / "metrics"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "labeler_comparison.csv", index=False)
    preds.to_csv(out / "labeler_predictions.csv", index=False)
    print(table.to_string(index=False))
