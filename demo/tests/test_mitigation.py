import os

import numpy as np
import pytest

from demo.backend.engine import REPO, Engine
from demo.backend.mitigation import Mitigation

RUN = os.path.join(REPO, "cnn_mlp", "results_v2", "kaggle_mlp_mask_s1")


@pytest.fixture(scope="module")
def m():
    return Mitigation(Engine(RUN))


def win(m):
    s = next(k for k, ok in m.baseline.items() if ok)
    return m.engine.get(s, m.engine.windows(s)[len(m.engine.windows(s)) // 2])[0]


def test_healthy_window_routes_healthy(m):
    r = m.run(win(m), [[]] * 8)
    assert r["route"] == "healthy" and r["faults"] == []


def test_dead_flux_loops_use_model_or_fallback(m):
    dead = [list(range(m.engine.n_probes[0]))] + [[]] * 7
    r = m.run(win(m), dead)
    assert r["route"] in {"module2", "physics_fallback"} and r["faults"]


def test_all_dead_abstains(m):
    r = m.run(win(m), [list(range(n)) for n in m.engine.n_probes])
    assert r["confidence"] == "ABSTAIN" and np.isfinite(r["psi"]).all()


def test_latency_is_measured(m):
    lat = m.run(win(m), [[]] * 8)["latency_ms"]
    parts = sum(v for k, v in lat.items() if k != "total")
    assert lat["total"] > 0 and abs(lat["total"] - parts) < 1.0
