# Demo Interface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A one-command local web app that reconstructs the 65x65 flux map live from sensor data, lets the presenter kill sensors, and shows Module 4's response, for a viva demo.

**Architecture:** A FastAPI backend wraps the existing checkpoint loader, boundary metric and Module 4 classes from `cnn_mlp/src/study/`. Test windows are cached once to npz so live serving needs no zarr reads. A Vite + React + TypeScript frontend is built and served by the same FastAPI process. Precomputed JSON replays are the fallback if a model fails to load.

**Tech Stack:** Python (existing `.venv`: torch 2.14 CPU, numpy 2.4, zarr 3, xarray, tokamark installed), FastAPI + uvicorn (to add), Vite + React + TypeScript + Plotly (Node 24 present), pytest, vitest.

**Spec:** `docs/superpowers/specs/2026-12-02-demo-interface-design.md`

## Global Constraints

- Everything new lives under `demo/` (`demo/backend`, `demo/frontend`, `demo/precompute`, `demo/tests`, `demo/data`).
- Python is `.venv\Scripts\python.exe` at the repo root (git-ignored; do not create another venv). Add only `fastapi` and `uvicorn` to it, listed in `demo/requirements-demo.txt`.
- `pyproject.toml` has `testpaths = ["cnn_mlp/tests"]`; run demo tests as `.venv\Scripts\python.exe -m pytest demo/tests`.
- Runs on a Windows laptop, CPU only, offline. One command starts everything: `run_demo.bat`, serving at `http://localhost:8000`.
- Endpoints: `GET /shots`, `POST /infer`, `GET /criticality`, `GET /results`. No others.
- Checkpoints: `cnn_mlp/results_v2/*/**/model/best_model.pt` with `run_config.json` one level up; the default run is `cnn_mlp/results_v2/kaggle_mlp_mask_s1` (failure-aware) with `kaggle_mlp_plain_s1` as the "plain" comparison.
- Model is built by `R.make_model(...)` from `pipeline_robustness` and loaded as in `cnn_mlp/src/study/run_local_eval.py:run_one` (do not re-implement the builder).
- Boundary error is `compute_boundary_error` from `cnn_mlp/src/study/physics_evaluation.py` (EFIT-truth, cm). Do not invent a new metric.
- Module 4 uses `FaultDetector`, `RouterV2`, `AdaptiveConformalGauge` from `cnn_mlp/src/study/adaptive_mitigation.py`. Latency shown is measured, never hardcoded.
- The repo path contains a space (`Deep Learning`); every path in scripts must be quoted.
- Failure-aware health flag per branch is 0 only when the whole branch is dead; single dead probes enter as standardised zeros (matches the model's training, see `run_info.json` note "health input = 0 only for fully lost branches").

## Review Focus

- **All 8 branches killed:** `/infer` still returns a result (route `physics_fallback`, confidence flag `ABSTAIN`), with no NaN and no 500.
- **Prediction with no closed boundary:** boundary error is the 50 cm sentinel in the harness; the API returns `boundary_error_cm: null` and `boundary_ok: false`, and the UI says "no closed boundary" instead of plotting 50.
- **Rapid toggling:** a slow earlier response must never overwrite a newer one in the UI.
- **Checkpoint or cache missing at start:** the server still starts, serves the replay fallback, and the UI shows a visible "REPLAY MODE" banner (never silent).
- **Start from a path with spaces, from any working directory:** `run_demo.bat` works when double-clicked.

---

### Task 1: Engine: load checkpoint and predict one cached window

**Files:**
- Create: `demo/requirements-demo.txt`, `demo/backend/__init__.py`, `demo/backend/engine.py`, `demo/precompute/build_windows.py`
- Test: `demo/tests/test_engine.py`

**Interfaces:**
- Produces: `demo/data/windows/meta.json` and `demo/data/windows/<shot_id>.npz` (keys `wid` (N,), `y0` (N,65,65) float32 true psi, `x0..x7` one array per sensor branch (N, T_b, P_b) standardised). `meta.json`: `{"branches": [{"name": str, "n_probes": int}], "shots": [int]}`.
- Produces: `class Engine` in `engine.py`:
  - `Engine(run_dir: str, windows_dir: str)`; raises `EngineLoadError` on failure.
  - `windows(shot: int) -> list[int]` window ids.
  - `get(shot: int, wid: int) -> tuple[list[np.ndarray], np.ndarray]` (per-branch inputs, true psi).
  - `predict(x: list[np.ndarray], dead: list[list[int]]) -> np.ndarray` (65,65). `dead[b]` lists dead probe indices of branch `b`; those columns are set to 0, and the branch health flag is 0 iff all its probes are dead.
  - `class EngineLoadError(Exception)`.

- [ ] **Step 1: Install and verify toolchain.** Run `.venv\Scripts\python.exe -m pip install fastapi uvicorn httpx pytest` and write the pinned versions to `demo/requirements-demo.txt`. Expected: `python -c "import fastapi, uvicorn, torch, zarr"` exits 0.
- [ ] **Step 2: Write `build_windows.py`.** For the 60 official test shots on disk (`runs/lstm_fa_robust/out/random/selection.json`, same trimming as `run_local_eval.py:run_one`), reuse `build_cache` / `build_data` to write one npz per shot, **skipping windows whose truth has no EFIT boundary** (the harness's `dropped_no_efit_lcfs`), then pick the ~10 shots with the most valid windows into `meta.json`. Run it. Expected: `demo/data/windows/meta.json` exists with 8 branches.
- [ ] **Step 3: Write the failing test** `test_engine_predicts_clean_window`: build `Engine` for the failure-aware run, take the first shot/window, assert `predict(x, [[]]*8).shape == (65, 65)`, finite, and that `compute_boundary_error(true, pred)` is below 10 cm (the model's clean test boundary error is 4.38 cm). Also `test_engine_load_error_on_missing_checkpoint` asserts `EngineLoadError` for a bad path.
- [ ] **Step 4: Run to verify it fails** (`ModuleNotFoundError: engine`).
- [ ] **Step 5: Implement `Engine`** following `run_local_eval.py:run_one` for model construction and `load_state_dict`; set `torch.set_num_threads(4)` and `model.eval()`; wrap loading failures in `EngineLoadError`.
- [ ] **Step 6: Run the tests.** Expected: PASS. Print the measured forward time; if one `predict` exceeds 300 ms on this CPU, stop and report before continuing (the click-to-update feel depends on it).
- [ ] **Step 7: Commit** `feat(demo): engine loads checkpoint and predicts cached windows`.

---

### Task 2: Metrics and kill-all handling

**Files:**
- Create: `demo/backend/metrics.py`
- Test: `demo/tests/test_metrics.py`

**Interfaces:**
- Consumes: `Engine.predict`, `Engine.get`.
- Produces: `boundary_error_cm(true_psi: np.ndarray, pred_psi: np.ndarray) -> float | None` (None when the predicted or true field has no closed contour, i.e. the harness sentinel); `contour_cm(psi: np.ndarray) -> list[list[float]]` (LCFS polyline in cm for plotting, empty list if none).

- [ ] **Step 1: Failing tests:** `test_identical_fields_zero_error` (error `== 0` or `< 1e-6`); `test_flat_field_returns_none` (all-zero prediction gives `None`, not 50.0); `test_contour_empty_for_flat_field`; `test_all_branches_dead_still_finite` using `Engine` with `dead=[all probes]` for each branch asserts finite output.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** both functions by calling `compute_boundary_error` / `extract_lcfs_contour` from `study/physics_evaluation.py`; map the 50 cm sentinel and NaN to `None`.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(demo): boundary error and contour helpers`.

---

### Task 3: Module 4 wrapper

**Files:**
- Create: `demo/backend/mitigation.py`
- Test: `demo/tests/test_mitigation.py`

**Interfaces:**
- Consumes: `Engine`, `boundary_error_cm`.
- Produces: `class Mitigation`:
  - `Mitigation(engine: Engine)`: fits `FaultDetector` on cached windows and calibrates the gauge once (split conformal, alpha 0.1, errors from clean + corrupted cached windows), caching the result in `demo/data/calibration.json` so later starts take under 5 s.
  - `run(x: list[np.ndarray], dead: list[list[int]]) -> dict` with keys `faults: list[str]`, `route: str` (one of `ROUTES_V2`), `delta_cm: float`, `confidence: "HIGH"|"LOW"|"ABSTAIN"`, `abort_alarm: bool`, `latency_ms: {"detector","router","model","gauge","total": float}`, and `psi: np.ndarray` (the mitigated prediction).

- [ ] **Step 1: Failing tests:** healthy window gives `route == "healthy"` and `faults == []`; dead flux-loop branch gives a route in `{"module2","physics_fallback"}` with `faults` non-empty; all 8 branches dead gives `confidence == "ABSTAIN"`; `latency_ms["total"]` is a measured float greater than 0 and `abs(total - sum(parts)) < 1.0`.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Dead probes become zero-filled windows; call `FaultDetector.detect_window`, `RouterV2.route_and_mitigate`, then `Engine.predict` on the mitigated window, then the gauge; time each stage with `time.perf_counter()`. `abort_alarm` is true when `clearance - delta_cm` is below `SAFETY_CLEARANCE_CM`. If `FaultDetector.fit` needs inputs not available from the cache, fit on the cached windows of the other shots and report the reason in the test failure rather than guessing.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(demo): module 4 wrapper with measured latency`.

---

### Task 4: API and replay fallback

**Files:**
- Create: `demo/backend/app.py`, `demo/precompute/build_fallback.py`
- Test: `demo/tests/test_api.py`

**Interfaces:**
- Consumes: `Engine`, `Mitigation`, `boundary_error_cm`, `contour_cm`.
- Produces (JSON over HTTP):
  - `GET /shots` -> `{"mode": "live"|"replay", "branches": [{"name": str, "n_probes": int}], "shots": [{"shot": int, "windows": [int]}]}`.
  - `POST /infer` body `{"shot": int, "window": int, "dead": int[][], "model": "plain"|"failure_aware", "mitigate": bool}` -> `{"mode", "true_psi": number[65][65], "pred_psi": number[65][65], "true_contour": [[r,z]], "pred_contour": [[r,z]], "boundary_error_cm": number|null, "boundary_ok": bool, "module4": {...as Task 3 without psi}, "infer_ms": number}`.
  - `GET /criticality` -> the parsed `cnn_mlp/results_v2/module34/mlp_fa_v3/criticality.json`.
  - `GET /results` -> `{"rows": [...]}` parsed from `cnn_mlp/results_v2/module34/mlp_fa_v3/mitigation_table.json`.
  - Serves `demo/frontend/dist` at `/` when it exists.
- Produces: `demo/data/fallback/replay.json`: precomputed `/infer` responses for the demo shots under the 5 demo scenarios (clean, 3 probes dead, magnetic group dead, temporal gap = flux branch dead, all dead), both models.

- [ ] **Step 1: Failing tests (FastAPI TestClient):** `test_shots_lists_ten_live`; `test_infer_clean_returns_grid_and_error` (`len(pred_psi) == 65`, `boundary_error_cm` is a float under 10); `test_infer_all_dead_no_500` (all probes of all 8 branches dead gives 200, `module4.confidence == "ABSTAIN"`, no NaN anywhere in the JSON); `test_no_boundary_returns_null_not_50` (monkeypatch the engine to return a flat field, expect `boundary_error_cm is None` and `boundary_ok is False`); `test_missing_checkpoint_serves_replay` (create the app with a bad run dir, expect `GET /shots` `mode == "replay"` and `POST /infer` for a replay scenario returns 200).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement `build_fallback.py`** to write `replay.json` using `Engine` + `Mitigation` for the chosen shots/scenarios, and **`app.py`** as `create_app(run_dirs: dict[str, str] | None = None) -> FastAPI`. On `EngineLoadError` or a missing cache, set `mode="replay"` and serve from `replay.json`; in replay mode an unknown request returns 404 with a clear message. Serialise NaN as `null` and round psi to 4 decimals.
- [ ] **Step 4: Run, expect PASS.** Also run `build_fallback.py` and commit its output only if under 5 MB; otherwise add `demo/data/` to `.gitignore` and document the regeneration command in the demo script (Task 7).
- [ ] **Step 5: Commit** `feat(demo): api with live and replay modes`.

---

### Task 5: Frontend scaffold and live reconstruction screen

**Files:**
- Create: `demo/frontend/` (Vite React-TS project), `demo/frontend/src/api.ts`, `demo/frontend/src/health.ts`, `demo/frontend/src/screens/Live.tsx`
- Test: `demo/frontend/src/health.test.ts`

**Interfaces:**
- Consumes: the Task 4 HTTP contract.
- Produces: `health.ts`: `toggleBranch(dead: number[][], b: number, nProbes: number): number[][]`, `toggleProbe(dead: number[][], b: number, p: number): number[][]`, `applyPreset(name: "random50" | "magnetic" | "gap" | "all", branches: {n_probes: number}[], seed: number): number[][]`. `api.ts`: `infer(req): Promise<InferResponse | null>` where a superseded request resolves to `null` (it aborts the previous in-flight request using `AbortController`).

- [ ] **Step 1: Scaffold** with `npm create vite@latest demo/frontend -- --template react-ts`, add `plotly.js-dist-min` and `react-plotly.js`, `vitest`. Set `base: "./"` and the dev proxy for `/infer`, `/shots`, `/criticality`, `/results` to `localhost:8000`.
- [ ] **Step 2: Failing tests in `health.test.ts`:** `toggleBranch` kills then revives a branch; `toggleProbe` does not mutate its input; `applyPreset("all")` marks every probe dead; `applyPreset("random50", ..., 1)` is deterministic for the same seed and kills 45% to 55% of probes.
- [ ] **Step 3: Run `npx vitest run`, expect FAIL; implement `health.ts`; run again, expect PASS.**
- [ ] **Step 4: Build `Live.tsx` and `api.ts`:** sensor panel (8 branch tiles, click to toggle a branch, expand to click single probes, preset buttons), true and predicted psi heatmaps side by side with both contours overlaid, boundary error in cm (shows "no closed boundary" when `boundary_ok` is false), model switch (plain / failure-aware), shot and window pickers, and a "REPLAY MODE" banner when `mode === "replay"`. Use the `frontend-design` skill for the visual design (dark, legible from the back of a room; not a default template). Requests fire on every change through `api.infer`, and a `null` result is ignored.
- [ ] **Step 5: Verify.** `npm run build` exits 0 with no type errors. Then start the backend (`.venv\Scripts\python.exe -m uvicorn demo.backend.app:app`), open the page with the preview tools, kill three probes, and check that the prediction and the error number change. Screenshot to confirm layout.
- [ ] **Step 6: Commit** `feat(demo): frontend scaffold and live reconstruction screen`.

---

### Task 6: Mitigation, criticality and results screens

**Files:**
- Create: `demo/frontend/src/screens/Mitigation.tsx`, `Criticality.tsx`, `Results.tsx`; modify `demo/frontend/src/App.tsx` (tab bar)
- Test: manual verification (below); no new unit logic beyond rendering.

**Interfaces:**
- Consumes: `InferResponse.module4`, `GET /criticality`, `GET /results`.

- [ ] **Step 1: `Mitigation.tsx`:** shows detected faults, route chosen, confidence flag, abort alarm, and a latency bar per stage with the 5 ms limit marked. Shown on the Live screen as a side panel and as its own tab.
- [ ] **Step 2: `Criticality.tsx`:** ranked sensor bar chart from `/criticality` with the minimal sensor set highlighted. Reuse the data as is; do not recompute.
- [ ] **Step 3: `Results.tsx`:** table from `/results` with the CNN+MLP vs CNN+LSTM comparison numbers from the README table (NRMSE 0.1419 vs 0.1969).
- [ ] **Step 4: Verify** `npm run build` exits 0; in the browser, kill the flux-loop branch and confirm the route and latency panel update, then open both tabs and confirm data renders with no console errors.
- [ ] **Step 5: Commit** `feat(demo): mitigation, criticality and results screens`.

---

### Task 7: One-command start, demo script, cold-start test

**Files:**
- Create: `run_demo.bat`, `demo/DEMO_SCRIPT.md`, `demo/tests/test_cold_start.py`
- Modify: `.gitignore` (ignore `demo/frontend/node_modules`)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Failing test `test_server_starts_and_serves_ui`:** start `uvicorn` as a subprocess from a different working directory, poll `GET /shots` until 200 (timeout 60 s), assert `GET /` returns HTML containing `<div id="root">`.
- [ ] **Step 2: Write `run_demo.bat`:** `cd /d "%~dp0"`, build the frontend if `demo\frontend\dist` is missing, then start `uvicorn demo.backend.app:app --port 8000` with `"%~dp0.venv\Scripts\python.exe"`, then open the browser. All paths quoted.
- [ ] **Step 3: Run the test, expect PASS.** Then run `run_demo.bat` from a copy of the folder path with spaces and check that the browser opens to the live screen.
- [ ] **Step 4: Write `DEMO_SCRIPT.md`:** 5 scenarios in order (clean; 3 probes dead; magnetic group dead; flux-loop branch dead; all dead), what to click, what number to point at, and the one-line talking point for each. Add the cold-start checklist: close other apps, run once 10 minutes before, what to do if the banner says REPLAY MODE.
- [ ] **Step 5: Cold-start dry run:** reboot-fresh sequence (new terminal, no env vars): `run_demo.bat`, run all 5 scenarios, record the click-to-update time for each in the script file.
- [ ] **Step 6: Commit** `feat(demo): run_demo.bat and demo script`.

---

## Self-Review

- **Spec coverage:** live inference (T1,T4), cached fallback with visible banner (T4,T5), all four screens (T5,T6), plain vs failure-aware (T4,T5), one command (T7), demo script (T7). Gaps: none.
- **Spec correction:** the spec says a clean venv is needed; the repo's own `.venv` already has torch, zarr, xarray and tokamark, so only fastapi and uvicorn are added. Task 1 Step 1 confirms this; if `torch.load` of a checkpoint fails there, stop and report.
- **Types:** `Engine.predict(x, dead)`, `Mitigation.run(x, dead)`, the `/infer` body field `dead: int[][]` and `health.ts`'s `number[][]` all use the same per-branch dead-probe-index structure.
- **Proportion:** the plan holds interfaces and test names; bodies are left to the builder except where the spec fixes values.
