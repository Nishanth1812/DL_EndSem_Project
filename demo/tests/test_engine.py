import os

import numpy as np
import pytest

from demo.backend.engine import REPO, Engine, EngineLoadError
from demo.backend.metrics import contour_cm, score

RUN = os.path.join(REPO, "cnn_mlp", "results_v2", "kaggle_mlp_mask_s1")


@pytest.fixture(scope="module")
def eng():
    return Engine(RUN)


def first(eng):
    s = eng.shots()[0]
    w = eng.windows(s)[0]
    return eng.get(s, w), eng.truth(s, w)


def test_engine_predicts_clean_window(eng):
    (x, y), tr = first(eng)
    p = eng.predict(x, [[]] * 8)
    assert p.shape == (65, 65) and np.isfinite(p).all()
    errs = []
    for s in eng.shots():
        for w in eng.windows(s)[::10]:
            x, y = eng.get(s, w)
            e, _ = score(y, eng.predict(x, [[]] * 8), eng.truth(s, w))
            errs.append(e)
    ok = [e for e in errs if e is not None]
    assert len(ok) > 0.9 * len(errs) and np.mean(ok) < 10  # the checkpoint's published clean boundary error is ~4-6 cm


def test_engine_load_error_on_missing_checkpoint():
    with pytest.raises(EngineLoadError):
        Engine(os.path.join(REPO, "nope"))


def test_identical_fields_small_error(eng):
    (x, y), tr = first(eng)
    e, psi_b = score(y, y, tr)
    assert e is not None and e < 3 and np.isfinite(psi_b)  # truth psi vs EFIT polygon: grid-resolution level only


def test_flat_field_returns_none(eng):
    (x, y), tr = first(eng)
    assert score(y, np.zeros((65, 65)), tr)[0] is None
    assert contour_cm(np.zeros((65, 65))) == []


def test_all_branches_dead_still_finite(eng):
    (x, y), tr = first(eng)
    dead = [list(range(n)) for n in eng.n_probes]
    p = eng.predict(x, dead)
    assert np.isfinite(p).all()
    score(y, p, tr)  # must not raise
