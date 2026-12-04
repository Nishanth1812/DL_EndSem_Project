# Robust 2D Tokamak Equilibrium Reconstruction from Sparse Wall Diagnostics Under Sensor Failure

**Course:** Deep Learning End-Semester Project  
**Team 15:** TokaMark Benchmark Reproduction & Novel Physics-Aware Robustness Research  
**Benchmark:** TokaMark `task_1-3` (UKAEA / IBM Fusion Foundation Models on FAIR-MAST Data)

---

## Quick start

Reference environment: **Python 3.11**, **torch 2.6.0** (recorded in `cnn_mlp/modal/app.py`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     POSIX: source .venv/bin/activate
pip install -r requirements.txt

# CPU smoke tests (~1 min, synthetic tensors, no data or GPU)
pytest
```

The full training/evaluation pipeline runs on Kaggle or Modal; see `cnn_mlp/modal/README.md`
and `scripts/setup.sh`. Upstream `tokamark` / `tokamark_baseline` checkouts are cloned by that
setup script and are not vendored here.

---

## 1. Project Overview

In magnetic confinement fusion (tokamaks like MAST), superheated plasma ($100,000,000^\circ\text{C}$) must be confined by magnetic fields without touching the vessel walls. Operators require continuous, real-time knowledge of the 2D poloidal magnetic flux map $\psi(R, Z)$ (a $65 \times 65$ grid) reconstructed from 8 sparse diagnostic signals on the vacuum vessel wall.

This repository hosts Team 15's dual-architecture investigation and novel research modules:
1. **Recurrent Track (`CNN + LSTM`):** Evaluates temporal memory for bridging signal dropouts across successive time windows.
2. **Spatial & Physics Track (`CNN + MLP`):** Located in [`cnn_mlp/`](cnn_mlp/), implements spatial channel isolation alongside **4 novel deep learning modules** (physics evaluation in cm, failure-aware mask training, PINN boundary loss, sensor criticality pruning, and adaptive mitigation).

---

## 2. Comparative Model Architecture & Results

Both architectures ingest 8 multi-rate diagnostic signals (flux loops, magnetic pickup coils, saddle loops, poloidal field coil currents, and plasma current $I_p$) sampled across 5 ms windows, mapping them into the continuous 2D equilibrium $\psi(R, Z)$.

| Evaluation Metric | CNN + MLP Track (`cnn_mlp/`) | CNN + LSTM Track (Root) | Physical & Engineering Takeaway |
| :--- | :---: | :---: | :--- |
| **Clean NRMSE** | **0.1419** | 0.1969 | MLP achieves **28% lower error** under clean conditions. |
| **Clean NMAE** | **0.0807** | 0.1118 | Consistent error reduction across all flux surfaces. |
| **Clean Physical MAE** | **0.00444 Wb** | 0.00688 Wb | Lower magnetic flux error across the cross-section. |
| **Sensor Robustness Sweep** | **Won 43 / 63 tasks** | Won 20 / 63 tasks | MLP wins on spatial channel dropouts; LSTM wins on temporal gaps. |
| **Novel Module 2 (PINN + Mask)** | **Val Loss: 0.8883** | — | **Lowest val loss recorded**; 11% physical MAE drop under 50% sensor failure. |

---

## 3. The 4 Novel Deep Learning Modules

To transition beyond baseline reproduction into defense-worthy novel DL research (aligned with supervisor Dr. Simi S's roadmap), the [`cnn_mlp/`](cnn_mlp/) track introduces:

1. **Module 1: Physics-Aware Evaluation Layer:**
   * Replaces computer vision pixel NRMSE (which is masked by 75% cold vacuum) with true physical metrics:
     * **Plasma Boundary Error:** Last Closed Flux Surface (LCFS) contour deviation in **centimeters**.
     * **Magnetic Axis Shift:** Sub-pixel quadratic peak shift in **centimeters**.
     * **X-Point Location Error:** Lower divertor magnetic saddle point ($\nabla \psi = 0$) shift in **centimeters**.
     * **False Wall-Proximity Alarm Rate:** Measuring emergency abort triggers when plasma approaches within $5\text{ cm}$ of the wall.

2. **Module 2: Failure-Aware Architecture & PINN Loss (`cnn_mlp/src/pipeline.py`):**
   * Conditions the network on a diagnostic health mask $M \in \{0, 1\}^8$ with feature gating.
   * Trains under structured sensor dropout (random probes, correlated magnetic groups, temporal gaps).
   * Enforces a Physics-Informed Neural Network (PINN) boundary loss matching measured Webers (Wb) at the 15 wall flux loops.

3. **Module 3: Physics-Grounded Sensor Criticality & Minimal Sensor Set:**
   * Ranks all 40 diagnostics by induced boundary displacement in centimeters.
   * Employs greedy backward pruning to discover the minimal sensor set (e.g. 18 of 40 probes) guaranteeing containment within $2\text{ cm}$.

4. **Module 4: Smart Adaptive Mitigation Brain:**
   * Real-time fault detector ($<0.5\text{ ms}$).
   * Dynamic mitigation router: temporal forward-fill for transient glitches, spatial neighbor interpolation for redundant probes, and routing to Module 2 for critical losses.
   * Outputs calibrated conformal confidence intervals ($\pm \delta\text{ cm}$).

---

## 4. Repository Structure

```
.
├── README.md
├── requirements.txt, pyproject.toml   <-- Dependencies; pytest config
├── configs/baseline.yaml              <-- LSTM baseline hyperparameters (num_workers: 0 avoids Docker shm hangs)
├── patches/tokamark_baseline.patch    <-- Our changes to upstream tokamark_baseline (applied by setup.sh)
├── scripts/                           <-- CNN+LSTM track entry points
│   ├── setup.sh                       <-- Pinned upstream clones, deps, patch
│   ├── download.py                    <-- Hugging Face tar downloader & zarr extractor
│   ├── run.py                         <-- One baseline train + eval run
│   └── kaggle_main.py                 <-- Kaggle batch driver (download, train on 2 GPUs, copy outputs)
├── docs/                              <-- Reports, mid-review, LSTM pipeline architecture
└── cnn_mlp/                           <-- CNN+MLP track and the 4 novel modules
    ├── src/                           <-- pipeline.py, robustness.py, modules, Kaggle notebooks, study/
    ├── tests/                         <-- CPU smoke tests (synthetic tensors)
    ├── scripts/                       <-- Analysis, table builders, notebook sync (archive/ = one-offs)
    ├── docs/                          <-- Architecture, viva guide, module deep dive
    ├── PPT/, walkthrough/, kernels/, modal/   <-- Slides, notebooks, Kaggle/Modal job definitions
    └── results/ (v1 runs), results_v2/ (ablation runs); each folder has a log and its settings
```

Git-ignored locally: `external/` (upstream clones), `data/`, `runs/`, `.venv/`.

---

## 5. How to Run on Kaggle

### Running the CNN+LSTM Track
```bash
python scripts/kaggle_main.py
```
*(Uses `configs/baseline.yaml` with `num_workers: 0` to prevent Docker shared-memory freezes).*

### Running the CNN+MLP & Novel Failure-Aware Track
1. Upload `cnn_mlp/src/tokamark_baseline_kaggle.ipynb` to Kaggle.
2. Select Accelerator: **GPU T4 x2**, Internet: **On**.
3. Toggle `FAILURE_AWARE = 1` in Cell 2 to train the novel Failure-Aware + PINN model, or `FAILURE_AWARE = 0` for the baseline.
4. Click **Run All**. Training finishes in ~2.5 hours and automatically saves `results.zip`.

---

## 6. Local Setup & Tests

```bash
pip install -r requirements.txt
bash scripts/setup.sh          # clones pinned upstream repos into external/
pytest                         # CPU smoke tests, ~1 min, needs runs/lstm_fa checkout
```

---

## License

MIT (c) 2026 Kalid. See [LICENSE](LICENSE).
