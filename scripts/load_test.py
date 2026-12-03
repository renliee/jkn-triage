import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
TEXTS = ROOT / "tests" / "fixtures" / "seed_labels.csv"


async def one(client: httpx.AsyncClient, sem: asyncio.Semaphore, text: str) -> tuple[float, bool]:
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.post("/predict", json={"reviews": [text]})
            ok = r.status_code == 200 and len(r.json()) == 1
        except (httpx.HTTPError, ValueError):
            ok = False
        return (time.perf_counter() - t0) * 1000, ok


async def run(url: str, n: int, concurrency: int, texts: list[str]) -> tuple[list[tuple[float, bool]], float]:
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, timeout=10, limits=limits) as client:
        t0 = time.perf_counter()
        results = await asyncio.gather(*(one(client, sem, texts[i % len(texts)]) for i in range(n)))
        return results, time.perf_counter() - t0


def summarize(results: list[tuple[float, bool]], seconds: float, concurrency: int) -> dict:
    ms = np.array([r[0] for r in results])
    errors = sum(not r[1] for r in results)
    return {
        "n_requests": len(results),
        "concurrency": concurrency,
        "errors": errors,
        "error_rate": errors / len(results),
        "p50_ms": round(float(np.percentile(ms, 50)), 1),
        "p95_ms": round(float(np.percentile(ms, 95)), 1),
        "p99_ms": round(float(np.percentile(ms, 99)), 1),
        "max_ms": round(float(ms.max()), 1),
        "requests_per_s": round(len(results) / seconds, 1),
    }


def failures(summary: dict, max_p95_ms: float) -> list[str]:
    out = []
    if summary["p95_ms"] > max_p95_ms:
        out.append(f"p95 {summary['p95_ms']} ms di atas batas {max_p95_ms} ms")
    if summary["errors"]:
        out.append(f"{summary['errors']} request gagal")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--max-p95-ms", type=float, default=300)
    ap.add_argument("--out", default=str(ROOT / "metrics" / "load_test.json"))
    args = ap.parse_args()

    texts = pd.read_csv(TEXTS)["text"].astype(str).tolist()
    results, seconds = asyncio.run(run(args.url, args.n, args.concurrency, texts))
    summary = summarize(results, seconds, args.concurrency)
    summary |= {"url": args.url, "max_p95_ms": args.max_p95_ms, "time": datetime.now(UTC).isoformat(timespec="seconds")}
    fails = failures(summary, args.max_p95_ms)
    summary["passed"] = not fails
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if fails:
        sys.exit("load test gagal: " + "; ".join(fails))


if __name__ == "__main__":
    main()
