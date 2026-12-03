import numpy as np

from scripts.simulate_retrain import simulate


def test_perfect_model_never_triggers():
    y = np.array(["layanan", "akun_login"] * 50)
    out = simulate(y, y.copy(), n=30, drop=0.05, runs=50, seed=1)
    assert out["acuan"] == 1.0 and out["peluang_acuan_tetap"] == 0 and out["peluang_acuan_ikut_acak"] == 0


def test_bigger_drop_triggers_less_often():
    y = np.array(["layanan", "akun_login"] * 50)
    p = y.copy()
    p[:20] = "error_teknis"
    small, big = (simulate(y, p, n=30, drop=d, runs=300, seed=1)["peluang_acuan_tetap"] for d in (0.02, 0.15))
    assert 0 < big < small
