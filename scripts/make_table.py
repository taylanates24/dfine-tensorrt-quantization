"""Print a Markdown table from a results JSONL file, or from the "rows" of a JSON file."""

import argparse
import json

COLUMNS = [
    "run_id", "precision", "tf32", "batch", "eval_batch", "map50_95", "map50", "ap_small", "ap_medium", "ap_large",
    "lat_model_median_ms", "lat_model_p95_ms", "lat_e2e_median_ms", "lat_e2e_p95_ms",
    "throughput", "gpu_mem_mb", "status",
]


def cell(v):
    if v is None:
        return ""
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+")
    p.add_argument("--columns", nargs="+", default=COLUMNS)
    args = p.parse_args()
    rows = []
    for f in args.results:
        text = open(f).read()
        rows += json.loads(text)["rows"] if f.endswith(".json") else map(json.loads, text.splitlines())
    used = [c for c in args.columns if any(r.get(c) is not None for r in rows)]
    print("| " + " | ".join(used) + " |")
    print("|" + "---|" * len(used))
    for r in rows:
        print("| " + " | ".join(cell(r.get(c)) for c in used) + " |")


if __name__ == "__main__":
    main()
