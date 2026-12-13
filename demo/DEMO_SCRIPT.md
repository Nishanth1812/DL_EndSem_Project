# Viva demo script (about 6 minutes)

## Before the panel arrives
1. Double-click `run_demo.bat` at the repo root. Wait for "Application startup complete" (about 30 s). The browser opens on <http://127.0.0.1:8000>.
2. Check the status top-right says **Live on CPU** (green dot). If it says **Replay** (amber dot), the checkpoints did not load; the demo still works for the five preset scenarios (see Fallback).
3. Open the three tabs once so nothing is cold. Pick shot **20509** (the only shot whose clean baseline is healthy).
4. Keep the laptop on mains power and close other heavy programs. Inference is CPU only.

## Walkthrough
**Live reconstruction** (shot 20509, window #28). Three maps: EFIT truth, baseline model, failure-aware model with Module 4. White line = EFIT plasma boundary, mint dashed = predicted boundary.

| Click | Expected (measured on this laptop) | What to say |
|---|---|---|
| Clean | baseline 2.9 cm, failure-aware 3.5 cm | With all sensors healthy both models are close; the failure-aware one pays a small price. |
| 3 probes dead | baseline 8.2 cm, failure-aware 4.2 cm | A few dead probes already hurt the baseline; Module 4 detects them and routes to the Module 2 path. |
| Magnetic probes dead | baseline 20.6 cm, failure-aware 5.8 cm | 76 of 115 channels gone. The baseline loses the boundary, the failure-aware model holds. |
| Flux loops dead | baseline 15.2 cm, failure-aware 4.8 cm | The most critical group in the Shapley ranking. |
| All sensors dead | baseline "no closed boundary", failure-aware 32.7 cm, route `physics_fallback` | No information left; the module says so and falls back to a linear flux estimate. It is not a good reconstruction and we do not claim it is. |

Then **click individual dots on the vessel** (or a group in the list) to kill sensors live and watch the errors and the Module 4 panel update.

**Module 4 panel** (right): detected faults, route chosen, boundary uncertainty (conformal, 90 % coverage), wall clearance, confidence badge, per-stage latency.

**Sensor criticality** tab: group Shapley bars (flux loops, solenoid current and the CCBV coils matter most), worst-case vs random k failures, minimal sensor set.

**Results** tab: boundary error for each failure type, with the clean row as the reference.

## Questions to expect, honest answers
- *Why ABSTAIN almost everywhere?* The conformal uncertainty (5 to 17 cm) is larger than the 5 cm wall safety margin, so the gauge declines to certify. The abort alarm is conservative for the same reason.
- *Is the wall real?* No. The wall is a proxy box, not the real vessel geometry.
- *Latency?* Total per-window cycle is tens of ms on a laptop CPU (median 16.5 ms in the Results tab, higher on first calls and under load). The 5 ms bar on the Live tab is the real-time target and is not met on CPU.
- *Which checkpoint?* One checkpoint, one seed (MLP, failure-aware). Several test shots are weak (12475, 12860, 14227, 16008, 19849, 23715, 28248 are marked "weak baseline"); use 20509 for the demo.
- *Test set?* The 27 shots available locally, not the official 60-shot split.

## Fallback
- Port 8000 busy: close the old window, or run `netstat -ano | findstr :8000` and kill that PID.
- Replay status: only the preset scenarios are available; probe clicking is disabled. Say so.
- Page blank: reload; check the black console window for a Python error.

## Regenerating machine-local files (`demo/data/` is git-ignored)
Run from the repo root with the repo venv:
```
.venv\Scripts\python.exe -m demo.precompute.make_selection
.venv\Scripts\python.exe -m demo.precompute.build_fallback
cd demo\frontend && npm install && npm run build
```
The window cache under `demo/data/cache` is built by `cnn_mlp/src/study/run_local_eval.py` with `TM_REF_SEL=demo/data/demo_selection.json` (see `demo/backend/engine.py` for the expected layout). Tests: `.venv\Scripts\python.exe -m pytest demo/tests -q` and `cd demo\frontend && npx vitest run`.
