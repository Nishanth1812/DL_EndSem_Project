# Demo interface design

Date: 2026-12-02. Status: awaiting approval.

## Intent
A live demo for the viva panel, run on the presenter's own laptop. It reconstructs the 65x65 poloidal flux map from the 8 wall sensor groups, lets the presenter break sensors and see how the failure-aware model and Module 4 cope. Panel questions like "what if you kill these sensors?" must be answerable on the spot.

## Goals
- Live model inference on CPU, with sub-second feedback when a sensor is toggled.
- One command to start; works offline.
- Shows all four modules, with most of the polish on the live reconstruction screen.

## Non-goals
- Training, deployment, auth, multi-user, mobile layout.
- Polished design on the criticality and results screens (reuse existing figures/tables).

## Anti-goals
- A demo that dies because one checkpoint fails to load. A precomputed fallback is required.
- A template-looking UI.

## Constraints
- Windows laptop, no GPU. Node 24 / npm 11 present. FastAPI, Plotly, matplotlib present.
- System Python is broken (torch 2.2 vs numpy 2.2.6), but the repo's own `.venv` has torch 2.14, numpy 2.4, zarr 3, xarray and tokamark; only fastapi + uvicorn must be added there. (Corrected after the plan recon.)
- Models are rebuilt from upstream `external/tokamark` + `external/tokamark_baseline` code, so those folders must exist on the demo laptop.
- Checkpoints: `cnn_mlp/results_v2/*/model/best_model.pt` (MLP mask is 1.2 MB). Data: `data/*.zarr` (232 shots).

## Approaches considered
1. **FastAPI + Vite/React/TypeScript SPA, live inference, cached fallback (chosen).** Full interactivity, real frontend, one process serves both.
2. Streamlit: rejected by the presenter (not a proper frontend).
3. Static replay page: cannot answer "what if" questions; rejected.
4. Notebook widgets: weak in front of a panel; rejected.

## Design (as decided)
- Backend: FastAPI. Endpoints `GET /shots`, `POST /infer` (shot, time slice, health mask, model -> true psi, predicted psi, boundary error cm, confidence band, Module 4 fault/route/latency/abort), `GET /criticality`, `GET /results`. Serves the built frontend on localhost:8000.
- Frontend: Vite + React + TypeScript; Plotly or canvas heatmaps.
- Screens: (1) live reconstruction with sensor toggles, presets, true vs predicted psi with boundary overlay, cm error, plain vs failure-aware switch; (2) mitigation brain with measured latency vs 5 ms limit; (3) sensor criticality from `module34/*/criticality.json`; (4) results tables.
- Fallback: a script precomputes ~10 demo shots x the fault scenarios to JSON; the backend serves those if live load fails.
- Run: `run_demo.bat`. Also a one-page demo script (5 scenarios, what to say).

## My calls (not yet confirmed by the presenter)
- Frontend-design skill for the look of screen 1.
- Reuse existing figures/tables for screens 3 and 4.
- Layout: `demo/backend`, `demo/frontend`, `demo/precompute`.

## Left to the builder
- Exact sensor-group layout, colours, plot library, API field names.
- Which 10 shots and which 5 scenarios, picked for visual impact.

## Build order
1. Venv; one checkpoint on one shot; measure forward-pass latency.
2. `/infer` plus precomputed fallback.
3. Screen 1, then 2-4.
4. `run_demo.bat`, demo script, cold-start test.
