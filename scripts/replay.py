import sys

import pandas as pd

from jkn_triage import monitor
from jkn_triage.config import path


def main(start: str, end: str):
    model, _ = monitor.load_champion()
    reviews = pd.read_parquet(path("raw"))
    preds_all = monitor.predict_df(model, reviews)

    rows, ranks, terms = [], [], []
    for ws in pd.date_range(start, end, freq="W-MON"):
        seen = preds_all[preds_all["at"] < ws + pd.Timedelta(weeks=1)]
        rows.append(monitor.weekly_stats(model, seen, reviews[["at", "text"]], ws))
        ranks.append(monitor.urgency_ranking(seen, ws))
        terms.append(monitor.rising_terms(reviews[["at", "text"]], ws))

    out = pd.DataFrame(rows)
    out.to_sql("replay_weekly", monitor.engine(), if_exists="replace", index=False)
    pd.concat(ranks).to_sql("replay_urgency", monitor.engine(), if_exists="replace", index=False)
    pd.concat(terms).to_sql("replay_terms", monitor.engine(), if_exists="replace", index=False)
    cols = ["week_start", "n_reviews", "n_error_teknis", "n_akun_login", "psi_4w", "spikes", "drift_alert"]
    print(out[cols].to_string(index=False))
    print()
    print(pd.concat(ranks).groupby("week_start").head(2).to_string(index=False))
    print()
    print(pd.concat(terms).groupby("week_start").head(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
