"""Software and GPU inventory of one environment, the same code on WSL2 and on Windows. Used by d1b_run.py env.

It also reads the GPU clock through NVML and runs the lock check of gpu_clock.py. A clock that is not held at
--lock-mhz ends the script with an error.
"""

import argparse
import json
import os
import platform
import sys
from importlib import metadata

import torch

from common import RESULTS_DIR, base_row, nvml_state
from gpu_clock import check_lock


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lock-mhz", type=int, required=True)
    args = p.parse_args()
    row = base_row()
    info = {k: row[k] for k in ("env", "gpu", "driver", "cuda", "tensorrt", "torch", "python")}
    info["platform"] = platform.platform()
    info["cpu_count"] = os.cpu_count()
    info["torch_cudnn"] = torch.backends.cudnn.version()
    info["torch_num_threads"] = torch.get_num_threads()
    info["idle_clocks"] = nvml_state()
    locked, info["lock_check"] = check_lock(args.lock_mhz)
    info["locked"] = locked
    info["packages"] = {d.metadata["Name"].lower().replace("_", "-"): d.version
                        for d in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower())}
    (RESULTS_DIR).mkdir(exist_ok=True)
    (RESULTS_DIR / "D1b_env_part.json").write_text(json.dumps(info, indent=1))
    print(info["env"], "clocks", info["idle_clocks"], "locked", locked, info["lock_check"])
    sys.exit(0 if locked else 3)


if __name__ == "__main__":
    main()
