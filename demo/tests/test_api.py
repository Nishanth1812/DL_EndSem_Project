import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from demo.backend import app as A


@pytest.fixture(scope="module")
def client():
    return TestClient(A.create_app())


@pytest.fixture(scope="module")
def shots(client):
    return client.get("/shots").json()


def body(shots, **kw):
    s = next(x for x in shots["shots"] if x["baseline_healthy"])
    return dict(shot=s["shot"], window=s["windows"][10], dead=[[] for _ in shots["branches"]], **kw)


def has_nan(o):
    if isinstance(o, float):
        return not np.isfinite(o)
    if isinstance(o, dict):
        return any(has_nan(v) for v in o.values())
    if isinstance(o, list):
        return any(has_nan(v) for v in o)
    return False


def test_shots_lists_live(shots):
    assert shots["mode"] == "live" and len(shots["branches"]) == 8 and len(shots["shots"]) >= 4 and len(shots["scenarios"]) == 5


def test_infer_clean_returns_grid_and_error(client, shots):
    r = client.post("/infer", json=body(shots)).json()
    assert len(r["pred_psi"]) == 65 and 0 <= r["boundary_error_cm"] < 15 and r["module4"]["route"] == "healthy"


def test_infer_all_dead_no_500(client, shots):
    b = body(shots)
    b["dead"] = [list(range(p["n_probes"])) for p in shots["branches"]]
    res = client.post("/infer", json=b)
    assert res.status_code == 200 and res.json()["module4"]["confidence"] == "ABSTAIN" and not has_nan(res.json())


def test_no_boundary_returns_null_not_50(client, shots, monkeypatch):
    live = client.app.state.backend
    monkeypatch.setattr(live.mit, "run", lambda x, dead, **kw: dict(psi=np.zeros((65, 65)), route="module2", faults=[], delta_cm=1.0,
                                                           confidence="LOW", abort_alarm=False, clearance_cm=9.0, latency_ms={"total": 1.0}))
    r = client.post("/infer", json=body(shots)).json()
    assert r["boundary_error_cm"] is None and r["boundary_ok"] is False


def test_missing_checkpoint_serves_replay(shots):
    if not os.path.exists(A.REPLAY):
        pytest.skip("run python -m demo.precompute.build_fallback first")
    c = TestClient(A.create_app(run_dirs={"failure_aware": "nope", "plain": "nope"}))
    s = c.get("/shots").json()
    assert s["mode"] == "replay"
    sc = s["scenarios"][3]
    r = c.post("/infer", json=dict(shot=s["shots"][0]["shot"], window=s["shots"][0]["windows"][0], dead=sc["dead"], model="failure_aware", mitigate=True))
    assert r.status_code == 200 and r.json()["mode"] == "replay"
    assert c.post("/infer", json=dict(shot=1, window=1, dead=sc["dead"])).status_code == 404


def test_models_table(client):
    m = client.get("/models").json()
    assert "mlp_fa_v3" in m and len(m) >= 2
    assert all(set(r) >= {"clean", "channel_loss_6"} and r["clean"] > 0 for r in m.values())
