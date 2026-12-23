"""Baseline training loss for the WeatherNext 2 main path.

Extracted from docs/weathernext2/wn2_demo.ipynb (load weights/data, extract
train inputs, build jitted functions, loss computation). Model/algorithm logic
is unchanged; only timing prints are added.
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
import xarray
import xarray_jax

from weathernext.utils import checkpoint
from weathernext.utils import data_utils
from weathernext.utils import fiddle_config_io
from weathernext.utils import xarray_tree
from weathernext.weathernext2 import fgn

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "WeatherNextCyclones_Mini"
SPLIT = "2024"
DATA_RESOLUTION = "1.0"
STEPS = "20"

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
train_inputs, train_targets, train_forcings = data_utils.extract_inputs_targets_forcings(
    example_batch,
    target_lead_times=slice("6h", "6h"),  # Only 1AR training.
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

# With ensemble wrapper for training on multiple samples.
config_train = config


@hk.transform
def loss_fn(inputs, targets, forcings):
  predictor = fgn.construct_predictor(config_train)
  loss, diagnostics = predictor.loss(inputs, targets, forcings)
  return xarray_tree.map_structure(
      lambda x: xarray_jax.unwrap_data(x.mean(), require_jax=True),
      (loss, diagnostics),
  )


loss_fn_jitted = jax.jit(loss_fn.apply)


def main():
  print("Train Inputs:  ", train_inputs.dims.mapping)
  print("Train Targets: ", train_targets.dims.mapping)
  print("Train Forcings:", train_forcings.dims.mapping)

  t_start = time.perf_counter()
  loss, diagnostics = loss_fn_jitted(
      ckpt.params,
      jax.random.PRNGKey(0),
      train_inputs,
      train_targets,
      train_forcings,
  )
  elapsed = time.perf_counter() - t_start
  print(f"loss computation time: {elapsed:.2f}s")
  print("Loss:", float(loss))
  print(diagnostics)


if __name__ == "__main__":
  main()

