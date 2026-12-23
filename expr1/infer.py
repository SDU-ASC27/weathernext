"""Baseline inference for the WeatherNext 2 main path.

Extracted from docs/weathernext2/wn2_demo.ipynb (load weights/data, extract
eval inputs, build jitted functions, autoregressive rollout). Model/algorithm
logic is unchanged; only timing prints are added.
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
os.environ["CUDA_SYSTEM_MEMORY_FALLBACK_ENABLED"] = "1"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "cuda_async"
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "jax_compilation_cache"),
)

import dataclasses
import time
from pathlib import Path

import haiku as hk
import jax
import numpy as np
import xarray
import xarray_jax

from weathernext.utils import checkpoint
from weathernext.utils import data_utils
from weathernext.utils import fiddle_config_io
from weathernext.utils import rollout
from weathernext.weathernext2 import fgn

REPO_ROOT = Path(__file__).resolve().parents[1]

# nsys profiling switches. Set NSYS_PROFILE=1 to wrap only steady-state
# rollout chunks in an NVTX range (load/compile/warmup stay outside). Run with:
#   nsys profile --capture-range=nvtx --nvtx-capture="steady@nsys" ... \
#     python3 expr1/infer.py
NSYS_PROFILE = os.environ.get("NSYS_PROFILE", "0") == "1"
NSYS_WARMUP_CHUNKS = int(os.environ.get("NSYS_WARMUP_CHUNKS", "1"))
NSYS_STEADY_CHUNKS = int(os.environ.get("NSYS_STEADY_CHUNKS", "10"))
NSYS_NVTX_NAME = "steady"
NSYS_NVTX_DOMAIN = "nsys"

if NSYS_PROFILE:
  import nvtx

MODEL_NAME = "WeatherNextCyclones_Mini"
SPLIT = "2024"
DATA_RESOLUTION = "1.0"
STEPS = "20"
NUM_ENSEMBLE_MEMBERS = 8

config_name = f"weathernext2/configs/{MODEL_NAME}"
weights_path = REPO_ROOT / f"weathernext2/params/{MODEL_NAME}_<{SPLIT}.npz"
data_path = (
    REPO_ROOT
    / (
        "weathernext2/dataset/source-hres_forecast_init-2024-10-07 00:00:00"
        f"_res-{DATA_RESOLUTION}_levels-13_steps-{STEPS}.nc"
    )
)

backend = jax.default_backend()
print(f"JAX backend: {backend}; devices: {jax.local_devices()}", flush=True)

example_batch = xarray.load_dataset(data_path).compute()
config = fiddle_config_io.get_fiddle_config_by_name(config_name)
with open(weights_path, "rb") as f:
  ckpt = checkpoint.load(f, fgn.CheckPoint)

task_config = config.task
eval_inputs, eval_targets, eval_forcings = data_utils.extract_inputs_targets_forcings(
    example_batch,
    target_lead_times=slice("6h", f"{(example_batch.sizes['time']-2)*6}h"),
    **dataclasses.asdict(task_config),
)

transformer_kwargs = config.predictor_kwargs["noisy_function_kwargs"][
    "mesh_model_ctor"
].keywords["transformer_kwargs"]
if backend == "gpu":
  transformer_kwargs["attention_type"] = "triblockdiag_mha"
elif backend == "tpu":
  transformer_kwargs.update({
      "block_q": 128,
      "block_kv": 128,
      "block_kv_compute": 128,
      "block_q_dkv": 128,
      "block_kv_dkv": 128,
      "block_kv_dkv_compute": 128,
  })

config_inference = fgn.PredictorConfig(
    task=config.task,
    predictor_constructor=config.predictor_constructor,
    predictor_kwargs=config.predictor_kwargs,
    predictor_wrappers=config.predictor_wrappers[:-1],  # Remove ensemble wrapper
)


@hk.transform
def run_forward(inputs, targets_template, forcings):
  predictor = fgn.construct_predictor(config_inference)
  return predictor(inputs, targets_template=targets_template, forcings=forcings)


run_forward_jitted = jax.jit(
    lambda rng, i, t, f: run_forward.apply(ckpt.params, rng, i, t, f)
)
# pmapped version for running inference in parallel across devices.
run_forward_pmap = xarray_jax.pmap(run_forward_jitted, dim="sample")


def main():
  print("Inputs:  ", eval_inputs.dims.mapping)
  print("Targets: ", eval_targets.dims.mapping)
  print("Forcings:", eval_forcings.dims.mapping)

  rng = jax.random.PRNGKey(0)
  rngs = np.stack(
      [jax.random.fold_in(rng, i) for i in range(NUM_ENSEMBLE_MEMBERS)], axis=0
  )

  chunk_gen = rollout.chunked_prediction_generator_multiple_runs(
      predictor_fn=run_forward_pmap,
      rngs=rngs,
      inputs=eval_inputs,
      targets_template=eval_targets * np.nan,
      forcings=eval_forcings,
      num_steps_per_chunk=1,
      num_samples=NUM_ENSEMBLE_MEMBERS,
      pmap_devices=jax.local_devices(),
  )

  if NSYS_PROFILE:
    import nvtx

    print(
        f"nsys profiling: warmup={NSYS_WARMUP_CHUNKS} "
        f"steady={NSYS_STEADY_CHUNKS} nvtx={NSYS_NVTX_NAME}@{NSYS_NVTX_DOMAIN}",
        flush=True,
    )
    # Warmup outside the capture range: triggers JIT compile and allocation.
    t_start = time.perf_counter()
    for chunk_idx in range(max(NSYS_WARMUP_CHUNKS, 0)):
      chunk = next(chunk_gen)
      jax.block_until_ready(chunk)
      print(
          f"warmup chunk {chunk_idx} done at {time.perf_counter()-t_start:.2f}s",
          flush=True,
      )
    chunks = []
    t_start = time.perf_counter()
    with nvtx.annotate(NSYS_NVTX_NAME, domain=NSYS_NVTX_DOMAIN):
      for steady_idx in range(max(NSYS_STEADY_CHUNKS, 1)):
        try:
          chunk = next(chunk_gen)
        except StopIteration:
          break
        jax.block_until_ready(chunk)
        print(
            f"steady chunk {steady_idx} done at "
            f"{time.perf_counter()-t_start:.2f}s",
            flush=True,
        )
        chunks.append(chunk)
    predictions = xarray.combine_by_coords(chunks)
    print(predictions)
    return

  chunks = []
  t_start = time.perf_counter()
  for chunk_idx, chunk in enumerate(chunk_gen):
    elapsed = time.perf_counter() - t_start
    print(f"chunk {chunk_idx} done at {elapsed:.2f}s", flush=True)
    chunks.append(chunk)
  total = time.perf_counter() - t_start
  predictions = xarray.combine_by_coords(chunks)
  print(f"total rollout time: {total:.2f}s")
  print(predictions)


if __name__ == "__main__":
  main()

