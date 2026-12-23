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

```bash
# 1. Virtual environment (any location)
python3 -m venv ~/venvs/weathernext-expr1
source ~/venvs/weathernext-expr1/bin/activate
python -m pip install -U pip setuptools wheel

# 2. gdm-xarray-jax pinned by setup.py
pip install "gdm-xarray-jax @ git+https://github.com/google-deepmind/xarray_jax.git@v0.1.1"
# If git access to github.com is blocked, fetch the tag tarball instead:
#   curl -L -o xarray_jax.tar.gz \
#     https://codeload.github.com/google-deepmind/xarray_jax/tar.gz/refs/tags/v0.1.1
#   tar xzf xarray_jax.tar.gz && pip install ./xarray_jax-0.1.1

# 3. Runtime dependencies (h5py is needed by the h5netcdf backend for the .nc input)
pip install chex colabtools dask dinosaur-dycore dm-haiku dm-tree fiddle \
  h5netcdf h5py jraph matplotlib numpy pandas pyproj rtree scipy trimesh \
  typing_extensions "xarray<=2026.2.0" xarray_tensorstore "jax[cuda13]"

# 4. Install the repository itself in editable mode
pip install --no-deps -e .
```

System requirements: `python3-venv` and `aria2c` (for downloads) in `PATH`.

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

## Observed baseline (one run)

- Hardware: single RTX 5090 32GB, JAX 0.12.2 (CUDA 13).
- `infer.py`: 160 chunks, 49.54 s total; first chunk 30.54 s including JIT
  compilation, subsequent chunks ~0.12 s.
- `loss.py`: 31.57 s, loss 1.2797832489013672 (did not OOM on this GPU).

