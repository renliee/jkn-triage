import yaml

from jkn_triage.config import ROOT
from scripts.load_test import failures, summarize


def test_summarize_counts_errors_and_percentiles():
    results = [(float(ms), True) for ms in range(1, 101)] + [(500.0, False)]
    s = summarize(results, seconds=2.0, concurrency=10)
    assert s["n_requests"] == 101 and s["errors"] == 1
    assert 95 <= s["p95_ms"] <= 97 and s["max_ms"] == 500.0
    assert s["requests_per_s"] == 50.5


def test_failures_on_slow_p95_or_any_error():
    ok = {"p95_ms": 120.0, "errors": 0}
    assert failures(ok, 300) == []
    assert len(failures({"p95_ms": 301.0, "errors": 0}, 300)) == 1
    assert len(failures({"p95_ms": 120.0, "errors": 1}, 300)) == 1


def test_ci_runs_load_test_with_thresholds():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci-cd.yml").read_text())
    steps = wf["jobs"]["build"]["steps"]
    names = [s.get("name") for s in steps]
    run = next(s["run"] for s in steps if s.get("name") == "Load test")
    assert "--n 500" in run and "--concurrency 10" in run and "--max-p95-ms 300" in run
    assert names.index("Integration test") < names.index("Load test") < names.index("Push image")
