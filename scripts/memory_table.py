"""Print Markdown tables from a results/memory_methods_*.json file."""

import json
import sys

d = json.load(open(sys.argv[1]))
cols = {
    "NVML used, immediate": lambda s: s["nvml_immediate"]["v2_used_mib"],
    "NVML used, after wait": lambda s: s["nvml_after_wait"]["v2_used_mib"],
    "nvidia-smi": lambda s: float(s["nvidia_smi_used_mib"]),
    "cudaMemGetInfo used": lambda s: s.get("cuda_mem_get_info_used_mib"),
    "torch allocated": lambda s: s.get("torch_allocated_mib"),
    "torch max allocated": lambda s: s.get("torch_max_allocated_mib"),
    "torch reserved": lambda s: s.get("torch_reserved_mib"),
}
print("| Stage (MiB) | " + " | ".join(cols) + " |")
print("|---|" + "---:|" * len(cols))
for s in d["stages"]:
    vals = [f(s) for f in cols.values()]
    print(f"| `{s['stage']}` | " + " | ".join("" if v is None else f"{v:.1f}" for v in vals) + " |")
print()
print("| Idle counter, 30 samples 1 s apart | Min | Max |\n|---|---:|---:|")
for k in d["idle_samples_1s"][0]:
    v = [x[k] for x in d["idle_samples_1s"]]
    print(f"| `{k}` | {min(v):.1f} | {max(v):.1f} |")
