"""Demo API. Live mode runs the checkpoints; if they cannot load, replay mode serves precomputed responses (demo/data/replay.json)."""
import json
import os
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from demo.backend.engine import BRANCH_NAMES, DEMO_DATA, REPO, Engine, EngineLoadError
from demo.backend.metrics import contour_cm, score
from demo.backend.rawdata import router as rawdata
from physics_evaluation import GEOM

RESULTS = os.path.join(REPO, "cnn_mlp", "results_v2")
RUN_DIRS = {"failure_aware": os.path.join(RESULTS, "kaggle_mlp_mask_s1"), "plain": os.path.join(RESULTS, "kaggle_mlp_plain_s1")}
M34 = os.path.join(RESULTS, "module34", "mlp_fa_v3")
REPLAY = os.path.join(DEMO_DATA, "replay.json")
DIST = os.path.join(REPO, "demo", "frontend", "dist")


def scenarios(n_probes):
    """The five demo scenarios as dead-probe lists per branch (also the replay keys)."""
    nb, none = len(n_probes), [[] for _ in n_probes]
    allb = lambda bs: [list(range(n_probes[b])) if b in bs else [] for b in range(nb)]  # noqa: E731
    three = [[] for _ in range(nb)]
    three[0], three[1] = [2, 9], [7]
    return [dict(name="Clean", dead=none), dict(name="3 probes dead", dead=three), dict(name="Magnetic probes dead", dead=allb({1, 2, 3})),
            dict(name="Flux loops dead", dead=allb({0})), dict(name="All sensors dead", dead=allb(set(range(nb))))]


class InferReq(BaseModel):
    shot: int
    window: int
    dead: list[list[int]]
    model: str = "failure_aware"
    mitigate: bool = True


def _clean(v):
    """JSON-safe: finite floats rounded, everything else None."""
    if isinstance(v, np.ndarray):
        return _clean(np.round(v, 4).tolist())
    if isinstance(v, float):
        return round(v, 4) if np.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


class Live:
    def __init__(self, run_dirs):
        from demo.backend.mitigation import Mitigation
        self.engines = {k: Engine(d) for k, d in run_dirs.items()}
        self.mit = Mitigation(self.engines["failure_aware"])
        self.main = self.engines["failure_aware"]
        s = next(k for k, ok in self.mit.baseline.items() if ok)
        for _ in range(2):  # warm-up: the first torch call is ~2 s
            self.infer(InferReq(shot=s, window=self.main.windows(s)[0], dead=[[] for _ in range(self.main.n_branches)]))

    def infer(self, r: InferReq):
        e = self.engines.get(r.model)
        if e is None or r.shot not in e.shots() or r.window not in e.windows(r.shot):
            raise HTTPException(404, "unknown model, shot or window")
        if len(r.dead) != e.n_branches:
            raise HTTPException(422, f"dead needs {e.n_branches} lists")
        x, y = e.get(r.shot, r.window)
        t0 = time.perf_counter()
        if r.mitigate:
            m = self.mit.run(x, r.dead, truth_psi=y, truth=e.truth(r.shot, r.window))
            psi = m.pop("psi")
        else:
            m, psi = None, e.predict(x, r.dead)
        ms = (time.perf_counter() - t0) * 1000
        err, psi_b = score(y, psi, e.truth(r.shot, r.window))
        return dict(mode="live", true_psi=y, pred_psi=psi, true_contour=contour_cm(y, psi_b) if psi_b is not None else [],
                    pred_contour=contour_cm(psi, psi_b) if psi_b is not None else [], boundary_error_cm=err, boundary_ok=err is not None,
                    module4=m, infer_ms=ms)

    def shots(self):
        e = self.main
        return dict(mode="live", branches=[dict(name=n, n_probes=p) for n, p in zip(BRANCH_NAMES, e.n_probes)],
                    shots=[dict(shot=s, windows=e.windows(s), baseline_healthy=bool(self.mit.baseline.get(s, True))) for s in e.shots()],
                    scenarios=scenarios(e.n_probes), geom=dict(r0=GEOM.r0, dr=GEOM.dr, z0=GEOM.z0, dz=GEOM.dz))


class Replay:
    def __init__(self, path):
        self.d = json.load(open(path))

    def infer(self, r: InferReq):
        for it in self.d["entries"]:
            if (it["shot"], it["window"], it["model"], it["mitigate"], it["dead"]) == (r.shot, r.window, r.model, r.mitigate, r.dead):
                return {**it["response"], "mode": "replay"}
        raise HTTPException(404, "REPLAY MODE: only the precomputed scenarios are available (checkpoint failed to load)")

    def shots(self):
        return {**self.d["shots"], "mode": "replay"}


def create_app(run_dirs=None, replay_path=REPLAY):
    try:
        backend = Live(run_dirs or RUN_DIRS)
    except (EngineLoadError, OSError, KeyError) as exc:
        print("LIVE MODE UNAVAILABLE ->", repr(exc), flush=True)
        if not os.path.exists(replay_path):
            raise
        backend = Replay(replay_path)
    app = FastAPI(title="Tokamak reconstruction demo")
    app.state.backend = backend

    @app.get("/shots")
    def shots():
        return JSONResponse(_clean(backend.shots()))

    @app.post("/infer")
    def infer(r: InferReq):
        return JSONResponse(_clean(backend.infer(r)))

    @app.get("/criticality")
    def criticality():
        return json.load(open(os.path.join(M34, "criticality.json")))

    @app.get("/results")
    def results():
        return json.load(open(os.path.join(M34, "mitigation_table.json")))

    @app.get("/models")
    def models():
        """Per-backbone Module 4 results (one precomputed mitigation_table.json each); no inference."""
        out = {}
        for d in sorted(os.listdir(os.path.join(RESULTS, "module34"))):
            f = os.path.join(RESULTS, "module34", d, "mitigation_table.json")
            if os.path.exists(f):
                out[d] = {k: v["boundary_mean_cm"] for k, v in json.load(open(f))["adaptive"].items() if isinstance(v, dict)}
        return out

    app.include_router(rawdata)
    if os.path.isdir(DIST):
        app.mount("/", StaticFiles(directory=DIST, html=True), name="ui")
    return app


def default_app():
    return create_app()
