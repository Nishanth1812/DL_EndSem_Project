import pytest
from fastapi.testclient import TestClient

from demo.backend import app as A, rawdata

pytestmark = pytest.mark.skipif(not rawdata._shots(), reason="no shots in data/")
client = TestClient(A.create_app(run_dirs={"failure_aware": "nope", "plain": "nope"}, replay_path=A.REPLAY))


def test_shot_list_and_signals():
    s = client.get("/data/shots").json()
    d = client.get(f"/data/{s[0]}").json()
    assert d["n_steps"] == len(d["eq_time"]) > 0 and len(d["flux_loops"]["v"]) == 15 and len(d["ccbv"]["v"]) == 40
    assert len(d["ip"]["t"]) <= 2 * rawdata.POINTS and len(d["ip"]["t"]) == len(d["ip"]["v"])


def test_psi_step_and_errors():
    s = client.get("/data/shots").json()
    p = client.get(f"/data/{s[0]}/psi/0").json()
    assert len(p["psi"]) == 65 and len(p["psi"][0]) == 65
    assert client.get(f"/data/{s[0]}/psi/9999").status_code == 404
    assert client.get("/data/1").status_code == 404


def test_shot_without_flux_map_still_serves_signals():
    for s in rawdata._shots():
        if rawdata._eq(rawdata._open(s)) is None:
            d = client.get(f"/data/{s}").json()
            assert d["n_steps"] == 0 and d["psi_range"] is None and len(d["flux_loops"]["v"]) == 15
            assert client.get(f"/data/{s}/psi/0").status_code == 404
            return
    pytest.skip("every local shot has a flux map")
