"""Boundary metrics for the demo, on top of the repo's EFIT-based physics_evaluation (no new metric)."""
import os
import sys

import contourpy
import numpy as np

_STUDY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "cnn_mlp", "src", "study")
if _STUDY not in sys.path:
    sys.path.insert(0, _STUDY)
from physics_evaluation import evaluate_window_physics, grid_to_physical_cm, lcfs_level  # noqa: E402,F401


def _segments(psi, level):
    """Contour segments (>= 8 points) of psi at level, as (R_cm, Z_cm) arrays."""
    segs = contourpy.contour_generator(z=np.asarray(psi, dtype=np.float64)).lines(level)
    return [np.column_stack(grid_to_physical_cm(s[:, 0], s[:, 1])) for s in segs if len(s) >= 8]


def contour_cm(psi, level=None):
    """LCFS polylines in cm, [[[r, z], ...], ...]; [] when the field is flat, non-finite or has no contour at `level`."""
    psi = np.asarray(psi)
    if not np.isfinite(psi).all():
        return []
    level = lcfs_level(psi) if level is None else level
    return [] if level is None else [s.tolist() for s in _segments(psi, level)]


def score(true_psi, pred_psi, truth):
    """(boundary_error_cm | None, psi_b) against the EFIT boundary of this window (`truth` from efit_truth.TruthIndex).

    The error is None when the prediction has no closed boundary loop at psi_b (the repo then reports a large placeholder), or a field is non-finite."""
    true_psi, pred_psi = np.asarray(true_psi), np.asarray(pred_psi)
    if not (np.isfinite(true_psi).all() and np.isfinite(pred_psi).all()):
        return None, None
    r = evaluate_window_physics(true_psi, pred_psi, truth=truth)
    b = r["boundary_mean_cm"]
    ok = bool(r.get("boundary_closed", True)) and np.isfinite(b)
    return (float(b) if ok else None), float(r["psi_b"])
