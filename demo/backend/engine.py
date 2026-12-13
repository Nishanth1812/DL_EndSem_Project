"""Loads a trained checkpoint and predicts psi from cached test windows (no zarr access at serve time)."""
import glob
import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STUDY = os.path.join(REPO, "cnn_mlp", "src", "study")
SRC = os.path.dirname(STUDY)
DEMO_DATA = os.path.join(REPO, "demo", "data")
BRANCH_NAMES = ["Flux loops", "Pickup coils (CCBV)", "Pickup coils (OBR)", "Pickup coils (OBV)", "Saddle loops",
                "PF coil currents", "Solenoid current", "Plasma current"]


class EngineLoadError(Exception):
    pass


class Engine:
    """Engine(run_dir, windows_dir): run_dir holds model/best_model.pt next to run_config.json; windows_dir the npz cache."""

    def __init__(self, run_dir, windows_dir=os.path.join(DEMO_DATA, "cache")):
        try:
            self._load(run_dir, windows_dir)
        except EngineLoadError:
            raise
        except BaseException as e:  # noqa: BLE001  (resolve_run raises SystemExit)
            raise EngineLoadError(f"{run_dir}: {e!r}") from e

    def _load(self, run_dir, windows_dir):
        files = sorted(glob.glob(os.path.join(windows_dir, "b*.npz")))
        if not files:
            raise EngineLoadError(f"no cached windows in {windows_dir}")
        sys.path[:0] = [p for p in (SRC, STUDY) if p not in sys.path]
        import run_local_eval as RL
        r = RL.resolve_run(os.path.abspath(run_dir))
        cfg = r["cfg"]
        ref = RL.REF
        os.environ.update(TM_TOKAMARK=os.path.join(ref, "tokamark"), TM_BASELINE=os.path.join(ref, "tokamark_baseline"),
                          TM_WORK=os.path.join(DEMO_DATA, "work"), TM_DATA_ROOT=os.path.join(DEMO_DATA, "dataroot"),
                          TM_DL_WORKERS="0", TM_BATCH="64", TM_MODEL=cfg["model"], TM_USE_DP="0",
                          TM_FAILURE_AWARE="1" if cfg.get("failure_aware") else "0")
        for k, e in (("dropout", "TM_DROPOUT"), ("d_model", "TM_D_MODEL"), ("tx_layers", "TM_TX_LAYERS"), ("tx_heads", "TM_TX_HEADS")):
            if cfg.get(k) is not None:
                os.environ[e] = str(cfg[k])
        for k in ("TM_VARIANT", "TM_RUN_TAG"):
            os.environ.pop(k, None)
        RL.stub_s3fs()
        import torch
        import pipeline_robustness as R
        import efit_truth as ET
        torch.set_num_threads(4)
        self.torch = torch
        self.failure_aware = bool(cfg.get("failure_aware"))
        z0 = np.load(files[0])
        nx = len([k for k in z0.files if k.startswith("x")])
        shapes = ([tuple(z0[f"x{i}"].shape[1:]) for i in range(nx)], [], [(1, 65, 65)])
        one = dict(shot_id=0, input=[np.zeros(sh, np.float32) for sh in shapes[0]], exogenous=[], y=[np.zeros(shapes[2][0], np.float32)])
        R.P.CFG.update(failure_aware=bool(cfg.get("failure_aware")), dropout=cfg.get("dropout") or 0.0)  # pipeline reads CFG once at import: set per checkpoint
        model = R.make_model(types.SimpleNamespace(dataset=[one]), RL.test_meta(R), shapes=shapes)
        model.load_state_dict(torch.load(r["ckpt"], map_location="cpu", weights_only=False))
        self.model = model.eval()
        self.n_branches = nx
        self.n_probes = [shapes[0][i][-1] if len(shapes[0][i]) == 4 else 1 for i in range(nx)]
        sid, wid, y, xs = [], [], [], [[] for _ in range(nx)]
        for f in files:
            z = np.load(f)
            sid.append(z["sid"]); wid.append(z["wid"]); y.append(z["y0"][:, 0])
            for i in range(nx):
                xs[i].append(z[f"x{i}"])
        sid, wid, y = np.concatenate(sid), np.concatenate(wid), np.concatenate(y)
        self._xs = [np.concatenate(x) for x in xs]
        self._wid, self._y = wid, y
        ti = ET.TruthIndex(os.path.join(REPO, "data"), outlier_yaml=os.path.join(
            ref, "tokamark", "artifacts", "signals_stats_random_split", "random_split_zscore_outlier.yaml"))
        self._by_shot, self._truth = {}, {}
        for k in range(len(sid)):
            tr = ti.get(int(sid[k]), int(wid[k]))
            if tr is not None and tr.get("lcfs_rz_m") is not None and len(tr["lcfs_rz_m"]) >= 8:  # windows without an EFIT boundary are skipped
                self._by_shot.setdefault(int(sid[k]), []).append(k)
                self._truth[k] = tr
        self.tag = r["tag"]

    def shots(self):
        return sorted(self._by_shot)

    def windows(self, shot):
        return [int(self._wid[k]) for k in self._by_shot[shot]]

    def _k(self, shot, wid):
        return next(k for k in self._by_shot[shot] if int(self._wid[k]) == wid)

    def get(self, shot, wid):
        k = self._k(shot, wid)
        return [x[k] for x in self._xs], self._y[k]

    def truth(self, shot, wid):
        return self._truth[self._k(shot, wid)]

    def predict(self, x, dead, mask=None):
        """x: per-branch arrays (no batch axis); dead[b]: dead probe indices of branch b. Returns psi (65, 65).
        mask: optional per-branch health flags overriding the one derived from `dead` (Module 4 passes its own)."""
        torch = self.torch
        xb, health = [], []
        for b, xi in enumerate(x):
            xi = np.array(xi, dtype=np.float32)
            idx = sorted(set(dead[b]))
            if idx:
                if self.n_probes[b] > 1:  # probes are the last axis: (1, 1, T, P)
                    xi[..., idx] = 0.0
                else:
                    xi[:] = 0.0  # single-probe branch
            health.append(0.0 if len(idx) >= self.n_probes[b] else 1.0)
            xb.append(torch.from_numpy(xi)[None])
        with torch.no_grad():
            kw = {"mask": torch.tensor([list(mask) if mask is not None else health], dtype=torch.float32)} if self.failure_aware else {}
            out = self.model(*xb, **kw)
        return out[0][0, 0].numpy().astype(np.float64)
