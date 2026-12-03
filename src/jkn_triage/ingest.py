import argparse
import logging
import time
from datetime import UTC, datetime, timedelta

import pandas as pd

from .config import load_config, path
from .pii import mask

log = logging.getLogger(__name__)
COLUMNS = ["review_id", "at", "score", "text", "app_version", "thumbs_up", "reply"]
MAX_REVIEWS = 30000


def fetch_reviews(app_id: str, since: datetime, lang: str, country: str) -> pd.DataFrame:
    from google_play_scraper import Sort, reviews

    rows, token = [], None
    while len(rows) < MAX_REVIEWS:
        for attempt in range(3):
            try:
                batch, token = reviews(
                    app_id, lang=lang, country=country, sort=Sort.NEWEST, count=200, continuation_token=token
                )
                break
            except Exception as e:
                log.warning("gagal ambil review (percobaan %d): %s", attempt + 1, e)
                time.sleep(5 * (attempt + 1))
        else:
            break
        if not batch:
            break
        rows += batch
        oldest = min(r["at"] for r in batch)
        log.info("%d review, paling lama %s", len(rows), oldest)
        if oldest < since or token is None:
            break
        time.sleep(1)

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = df[df["at"] >= since]
    return pd.DataFrame(
        {
            "review_id": df["reviewId"].astype(str),
            "at": pd.to_datetime(df["at"]),
            "score": df["score"].astype(int),
            "text": df["content"].map(mask),
            "app_version": df["reviewCreatedVersion"].astype("string"),
            "thumbs_up": df["thumbsUpCount"].fillna(0).astype(int),
            "reply": df["replyContent"].map(mask),
        }
    )


def merge_save(new: pd.DataFrame) -> pd.DataFrame:
    out = path("raw")
    if out.exists():
        new = pd.concat([pd.read_parquet(out), new], ignore_index=True)
    new = new.drop_duplicates("review_id", keep="last").sort_values("at").reset_index(drop=True)
    new.to_parquet(out, index=False)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=2)
    args = ap.parse_args()
    cfg = load_config()
    since = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=args.days)
    new = fetch_reviews(cfg["app_id"], since, lang=cfg["lang"], country=cfg["country"])
    allr = merge_save(new)
    print(f"review baru: {len(new)}, total tersimpan: {len(allr)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
