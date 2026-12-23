# expr1 baseline scripts

Baseline scripts extracted from `docs/weathernext2/wn2_demo.ipynb` for the
WeatherNextCyclones_Mini main path. Model and algorithm logic are unchanged;
only wall-clock timing prints were added.

## Files

| File | Purpose |
|---|---|
| `download.py` | Downloads the Mini weights and the sample HRES dataset via `aria2c` into `<repo>/weathernext2/{params,dataset}` |
| `infer.py` | Runs the eval rollout (`num_ensemble_members=8`, `num_steps_per_chunk=1`) and prints per-chunk and total time |
| `loss.py` | Runs the training loss (`predictor.loss` with the ensemble wrapper) and prints the loss and diagnostics |

## Environment setup

Tested with Python 3.12, JAX 0.12.2, and an NVIDIA GPU with CUDA 13 support.

System requirements: `python3-venv` and `aria2c` (for downloads) in `PATH`.

Runtime dependencies are pinned in `expr1/requirements.lock`, generated from
`expr1/requirements.txt` with `uv pip compile`. Install from the lock instead
of ad-hoc package names so dependency updates do not change baseline behavior.

```bash
# 1. Virtual environment (any location)
python3 -m venv ~/venvs/weathernext-expr1
source ~/venvs/weathernext-expr1/bin/activate
python -m pip install -U pip

# 2. Install pinned runtime dependencies
pip install -r expr1/requirements.lock
# Alternative with uv (from the repository root):
#   uv pip sync expr1/requirements.lock --python ~/venvs/weathernext-expr1/bin/python

# 3. Install the repository itself in editable mode
pip install --no-deps -e .
```

Notes:

- `expr1/requirements.txt` lists the top-level requirements and is the input for
  regenerating the lock:
  `uv pip compile expr1/requirements.txt --python-version 3.12 -o expr1/requirements.lock`.
- To change or add a dependency, edit `expr1/requirements.txt` and regenerate
  `expr1/requirements.lock`; do not install packages ad hoc.
- `gdm-xarray-jax` is pinned to the `v0.1.1` git tag (resolved to a commit in
  the lock). The `h5py` package is required by the `h5netcdf` backend used to
  read the sample `.nc` dataset, and is listed in the requirements.
- Tested baseline commands below assume the lock's versions; changing any
  locked version may change timings or numerical results.

## Data download

```bash
python expr1/download.py
```

This downloads via `aria2c --max-connection-per-server=16 --min-split-size=1M`
(with `--connect-timeout=5` to skip unreachable GCS endpoints):

- `weathernext2/params/WeatherNextCyclones_Mini_<2024.npz` (~227 MB)
- `weathernext2/dataset/source-hres_forecast_init-2024-10-07 00:00:00_res-1.0_levels-13_steps-20.nc` (~580 MB)

Both files are excluded from git and must exist before running the scripts.

## Running

```bash
# Inference baseline
python expr1/infer.py

# Loss baseline
python expr1/loss.py
```

The scripts set `CUDA_VISIBLE_DEVICES` to `6` by default (`setdefault`, so an
existing value is kept) and set
`CUDA_SYSTEM_MEMORY_FALLBACK_ENABLED=1` and
`XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` before importing JAX, matching the
notebook setup. Override the visible GPU with, for example:

```bash
CUDA_VISIBLE_DEVICES=0 python expr1/infer.py
```

On GPU `infer.py` switches the mesh transformer to `attention_type="triblockdiag_mha"`
exactly as in the notebook.

### nsys steady-state profiling

Set `NSYS_PROFILE=1` to capture only the steady-state iterations (load, JIT
compile, and warmup runs stay outside the NVTX range). Example for `infer.py`:

```bash
NSYS_PROFILE=1 NSYS_WARMUP_CHUNKS=1 NSYS_STEADY_CHUNKS=10 \
nsys profile \
  --capture-range=nvtx \
  --nvtx-capture="steady@nsys" \
  --capture-range-end=stop \
  -o baseline_infer_steady \
  -t cuda,nvtx,osrt --cuda-graph-trace=node:nvtx-precapture \
  python3 expr1/infer.py
```

For `loss.py` use `NSYS_WARMUP_STEPS` / `NSYS_STEADY_STEPS` instead of
`NSYS_WARMUP_CHUNKS` / `NSYS_STEADY_CHUNKS`.

### ncu steady-state profiling

Use `NSYS_PROFILE=1` together with Nsight Compute to collect detailed metrics
for selected kernels during the steady-state iterations. Example for `infer.py`
(profiles the first 3 launches of kernels matching `loop_divide_fusion_15`):

```bash
NSYS_PROFILE=1 NSYS_WARMUP_CHUNKS=1 NSYS_STEADY_CHUNKS=10 \
ncu --set full -k regex:loop_divide_fusion_15 --launch-count 3 \
  -o baseline_infer_steady_kern python3 expr1/infer.py
```

## Observed baseline (one run)

- Hardware: single RTX 5090 32GB, JAX 0.12.2 (CUDA 13).
- `infer.py`: 160 chunks, 38.48 s total; first chunk 19.91 s including JIT
  compilation, subsequent chunks ~0.11 s.
- `loss.py`: 23.80 s, loss 1.2797917127609253 (did not OOM on this GPU).

