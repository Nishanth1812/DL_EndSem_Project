"""Module 4 wrapper: detect -> route -> (model | physics fallback) -> conformal confidence, with measured latency."""
import os
import pickle
import time

import numpy as np

from demo.backend.engine import BRANCH_NAMES, DEMO_DATA
from demo.backend.metrics import score
from adaptive_mitigation import (ROUTES_V2, AdaptiveConformalGauge, FaultDetector, RouterV2, difficulty_features)  # study/ is on sys.path via metrics
from fault_models import WindowLayout
from physics_evaluation import SAFETY_CLEARANCE_CM, compute_wall_proximity, extract_lcfs_contour
from virtual_sensor import LinearFluxFallback, fit_physics_fallback, fit_virtual_sensors

CACHE = os.path.join(DEMO_DATA, "mitigation.pkl")
ALPHA = 0.1


def _dead_window(x, dead):
    out = []
    for xi, idx in zip(x, dead):
        xi = np.array(xi, dtype=np.float64)
        if len(idx):
            if xi.size and xi.squeeze().ndim == 2:
                xi[..., list(idx)] = 0.0
            else:
                xi[:] = 0.0  # single-probe branch
        out.append(xi)
    return out


class Mitigation:
    """Mitigation(engine): fits the detector, virtual sensors, physics fallback and gauge on cached windows (a few seconds), then
    caches the fitted parts in demo/data/mitigation.pkl."""

    def __init__(self, engine, cache=CACHE):
        self.engine = engine
        shots = engine.shots()
        cut1, cut2 = int(len(shots) * 0.6), int(len(shots) * 0.8)
        if os.path.exists(cache):
            self.__dict__.update(pickle.load(open(cache, "rb")))
        else:
            self._fit(shots[:cut1], shots[cut1:cut2], shots[cut2:])
            self.router = RouterV2(None, self.L, self.bank, self.fb)
            self.baseline = self._baseline()
            pickle.dump({k: getattr(self, k) for k in ("L", "det", "bank", "fb", "gauge", "baseline")}, open(cache, "wb"))
        self.router = RouterV2(None, self.L, self.bank, self.fb)

    def _baseline(self):
        """{shot: True} when the detector finds the RAW data healthy (>= 90% of sampled windows); some shots contain probes that were already dead."""
        out = {}
        for s in self.engine.shots():
            ws = self.engine.windows(s)[::8]
            out[s] = np.mean([self._run(self.engine.get(s, w)[0], [[]] * self.engine.n_branches)["route"] == "healthy" for w in ws]) >= 0.9
        return out

    def _windows(self, shots, stride):
        return [(s, w) for s in shots for w in self.engine.windows(s)[::stride]]

    def _fit(self, tr_shots, cal_shots, g_shots):
        E = self.engine
        tr = self._windows(tr_shots, 2)
        self.L = L = WindowLayout(E.get(*tr[0])[0])
        X = lambda ws: np.stack([L.flatten(E.get(*w)[0]) for w in ws])  # noqa: E731
        Xtr = X(tr)
        self.det = FaultDetector().fit(Xtr, X(self._windows(cal_shots, 2)))
        self.bank = fit_virtual_sensors(Xtr)
        feats = np.stack([LinearFluxFallback.features(x) for x in Xtr])
        self.fb = fit_physics_fallback(feats, np.stack([E.get(*w)[1] for w in tr]))
        self.router = RouterV2(None, L, self.bank, self.fb)
        rng = np.random.default_rng(0)
        errs, fts = [], []
        for s, w in self._windows(g_shots, 3):
            x, y = E.get(s, w)
            r = self._run(x, self.random_scenario(rng))
            e, _ = score(y, r["psi"], E.truth(s, w))
            errs.append(e if e is not None else 50.0)
            fts.append(r["difficulty"])
        self.gauge = AdaptiveConformalGauge(alpha=ALPHA)
        self.gauge.calibrate_adaptive(np.array(errs), np.array(fts))

    def random_scenario(self, rng):
        nb, P = self.engine.n_branches, self.engine.n_probes
        kind = rng.integers(4)
        dead = [[] for _ in range(nb)]
        if kind == 1:  # 3 random probes
            for _ in range(3):
                b = int(rng.integers(nb))
                dead[b] = sorted(set(dead[b]) | {int(rng.integers(P[b]))})
        elif kind == 2:  # one whole branch
            b = int(rng.integers(nb))
            dead[b] = list(range(P[b]))
        elif kind == 3:  # 30% of probes
            dead = [sorted(rng.choice(P[b], int(round(0.3 * P[b])), replace=False).tolist()) for b in range(nb)]
        return dead

    def _run(self, x, dead):
        E, L = self.engine, self.L
        lat = {}
        t0 = time.perf_counter()
        win = _dead_window(x, dead)
        det = self.det.detect_window(win, L)
        lat["detector"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        dec = self.router.decide(det, L)
        rep = self.router.apply(win, det, dec, L)
        lat["router"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        if dec.use_fallback:
            avail = (~det.flagged | dec.transient | dec.virtual) & ~dec.lost & ~det.absent
            psi, route = self.fb.predict(self.fb.features(L.flatten(rep)), avail), "physics_fallback"
        else:
            psi, route = E.predict(rep, [[]] * len(rep), mask=dec.branch_mask), dec.route
        lat["model"] = time.perf_counter() - t2
        dec.route = route
        return dict(det=det, dec=dec, psi=psi, route=route, lat=lat, difficulty=difficulty_features(det, dec))

    def run(self, x, dead):
        """x: per-branch window, dead: dead probe indices per branch. Returns the Module 4 verdict plus the mitigated psi."""
        r = self._run(x, dead)
        t3 = time.perf_counter()
        psi, det, dec = r["psi"], r["det"], r["dec"]
        all_lost = bool((dec.branch_mask == 0).all()) or dec.lost.all()
        contour = extract_lcfs_contour(psi) if np.isfinite(psi).all() else None
        a = self.gauge.assess_clearance(compute_wall_proximity(contour), r["route"], r["difficulty"], valid=not all_lost and contour is not None)
        lat = {k: v * 1000 for k, v in r["lat"].items()}
        lat["gauge"] = (time.perf_counter() - t3) * 1000
        lat["total"] = sum(lat.values())
        faults = []
        for b, name in enumerate(BRANCH_NAMES[: self.L.n_branches]):
            ch = self.L.channels_of(b)
            n = int(det.flagged[ch].sum())
            if n:
                faults.append(f"{name}: {n}/{len(ch)} probes ({det.kind[ch][det.flagged[ch]][0]})")
        return dict(faults=faults, route=r["route"], delta_cm=float(a["delta_cm"]), confidence=a["confidence"],
                    abort_alarm=bool(a["alarm"]), clearance_cm=float(a["clearance_cm"]), latency_ms=lat, psi=psi)
