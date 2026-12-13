"""Raw shot browser: reads data/<shot>.zarr directly (no model), downsampled for plotting."""
import os

import numpy as np
import zarr
from fastapi import APIRouter, HTTPException

from demo.backend.engine import REPO

DATA = os.path.join(REPO, "data")
router = APIRouter(prefix="/data")
POINTS = 300  # per signal; the plots are ~350 px wide
INPUT_GROUPS = ("magnetics", "pf_active", "equilibrium")


def _shots():
    return sorted(int(f[:-5]) for f in os.listdir(DATA) if f.endswith(".zarr") and f[:-5].isdigit()) if os.path.isdir(DATA) else []


def _open(shot):
    if shot not in _shots():  # also keeps `shot` from ever being used as a path
        raise HTTPException(404, f"shot {shot} is not in {DATA}")
    return zarr.open_group(os.path.join(DATA, f"{shot}.zarr"), mode="r")


def _l(a, nd=4):
    """Rounded list; NaN/inf become null so the JSON stays valid."""
    a = np.round(np.asarray(a, dtype=float), nd)
    return np.where(np.isfinite(a), a, None).tolist()


def _ds(t, v):
    s = max(1, len(t) // POINTS)
    return dict(t=_l(np.asarray(t)[::s], 3), v=_l(np.asarray(v)[..., ::s], 3))


def _eq(g):
    eq = dict(g.groups()).get("equilibrium")
    return eq if eq is not None and "psi" in eq else None


@router.get("/shots")
def shots():
    return _shots()


@router.get("/{shot}")
def shot_data(shot: int):
    g = _open(shot)
    m, pf, eq = g["magnetics"], g["pf_active"], _eq(g)
    t = m["time"][:]
    psi = eq["psi"][:] if eq is not None else None  # 31 of the 232 shots have no EFIT flux map
    return dict(shot=shot, n_steps=0 if psi is None else psi.shape[2], eq_time=[] if psi is None else _l(eq["time"][:], 3),
                psi_range=None if psi is None else [float(np.nanmin(psi)), float(np.nanmax(psi))],
                ip=_ds(t, m["ip"][:] / 1e3), flux_loops=_ds(t, m["flux_loop_flux"][:]), ccbv=_ds(t, m["b_field_pol_probe_ccbv_field"][:]),
                pf_coils=_ds(pf["time"][:], pf["coil_current"][:] / 1e3), solenoid=_ds(pf["time"][:], pf["solenoid_current"][:] / 1e3),
                unused=[k for k, _ in g.groups() if k not in INPUT_GROUPS])


@router.get("/{shot}/psi/{step}")
def psi_step(shot: int, step: int):
    eq = _eq(_open(shot))
    if eq is None or not 0 <= step < eq["psi"].shape[2]:
        raise HTTPException(404, "step out of range")
    contour = []
    if "lcfs_r" in eq:  # not every shot stores the boundary
        r, z = eq["lcfs_r"][:, step], eq["lcfs_z"][:, step]
        ok = np.isfinite(r) & np.isfinite(z)  # the boundary is NaN-padded
        if ok.any():
            contour = [np.stack([r[ok], z[ok]], 1).round(4).tolist()]
    return dict(psi=_l(eq["psi"][:, :, step].T), contour=contour)
