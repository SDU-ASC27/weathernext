"""Download WeatherNextCyclones_Mini weights and sample inputs via aria2c.

Layout follows the paths used by docs/weathernext2/wn2_demo.ipynb:
  <repo_root>/weathernext2/params/WeatherNextCyclones_Mini_<2024.npz
  <repo_root>/weathernext2/dataset/source-hres_forecast_init-2024-10-07 00:00:00_res-1.0_levels-13_steps-20.nc
"""

import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
BUCKET_URL = "https://storage.googleapis.com/dm_graphcast"

MODEL_NAME = "WeatherNextCyclones_Mini"
SPLIT = "2024"
DATA_RESOLUTION = "1.0"
STEPS = "20"

FILES = [
    f"weathernext2/params/{MODEL_NAME}_<{SPLIT}.npz",
    (
        "weathernext2/dataset/source-hres_forecast_init-2024-10-07 00:00:00"
        f"_res-{DATA_RESOLUTION}_levels-13_steps-{STEPS}.nc"
    ),
]


def download(rel_path: str) -> None:
  dest = REPO_ROOT / rel_path
  dest.parent.mkdir(parents=True, exist_ok=True)
  if dest.exists() and dest.stat().st_size > 0:
    print(f"[skip] {rel_path} ({dest.stat().st_size} bytes)")
    return
  url = f"{BUCKET_URL}/{quote(rel_path, safe='/')}"
  cmd = [
      "aria2c",
      "--max-connection-per-server=16",
      "--min-split-size=1M",
      "--connect-timeout=5",
      "--auto-file-renaming=false",
      "--continue=true",
      "-d",
      str(dest.parent),
      "-o",
      dest.name,
      url,
  ]
  print("+", " ".join(cmd), flush=True)
  subprocess.run(cmd, check=True)


def main() -> None:
  if shutil.which("aria2c") is None:
    raise SystemExit("aria2c not found in PATH")
  for rel_path in FILES:
    download(rel_path)
  print("Done.")


if __name__ == "__main__":
  main()

