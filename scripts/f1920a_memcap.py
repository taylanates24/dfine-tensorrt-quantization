"""F1920a: how much GPU memory one process can allocate on this machine (WSL2), in chunks of several sizes.

Each chunk size runs in a new process: torch.empty chunks until the first out-of-memory error, then the amount held and
the free memory the driver reports at that moment. --expandable repeats one size with PYTORCH_CUDA_ALLOC_CONF
expandable_segments:True. Rows in results/F1920a_gpu_limit.jsonl.
"""

import json
import os
import subprocess
import sys

from common import RESULTS_DIR, now, repo_commit

CHILD = r"""
import json, sys, torch
mb = int(sys.argv[1]); free0, total = torch.cuda.mem_get_info(); xs = []
try:
    while True:
        xs.append(torch.empty(mb * 2**20, dtype=torch.uint8, device="cuda"))
except torch.cuda.OutOfMemoryError:
    pass
print(json.dumps({"chunk_mib": mb, "allocated_gib": len(xs) * mb / 1024, "free_at_start_gib": free0 / 2**30,
                  "free_at_stop_gib": torch.cuda.mem_get_info()[0] / 2**30, "total_gib": total / 2**30}))
"""


def main():
    runs = [(mb, False) for mb in (64, 256, 1024, 4096)] + [(256, True)]
    with open(RESULTS_DIR / "F1920a_gpu_limit.jsonl", "a") as f:
        for mb, expandable in runs:
            env = os.environ | ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"} if expandable else {})
            out = subprocess.run([sys.executable, "-c", CHILD, str(mb)], capture_output=True, text=True, env=env)
            row = json.loads(out.stdout.strip().splitlines()[-1]) | {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(),
                                                                    "expandable_segments": expandable, "status": "valid"}
            f.write(json.dumps(row) + "\n")
            print(row)


if __name__ == "__main__":
    main()
