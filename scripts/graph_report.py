"""Tables of reports/latency_cuda_graph_<date>.md from results/latency_cuda_graph.jsonl. Prints Markdown.

  python scripts/graph_report.py [--tag LGab]

A/B: every repeat of master's latency.py (<tag>-master) and of this branch's (<tag>-graph) on the same engine, in the
order they ran, then the medians of each side and the difference. The byte check and the off-lock clock samples are
read from the note of each row.
"""

import argparse
import json
import re
from statistics import median

from common import RESULTS_DIR


def num(x, d=3):
    return "-" if x is None else f"{x:.{d}f}".replace(".", ",")


def pct(new, old):
    return f"{100 * (new - old) / old:+.1f} %".replace(".", ",")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="LGab")
    args = p.parse_args()
    rows = [json.loads(x) for x in open(RESULTS_DIR / "latency_cuda_graph.jsonl")]
    rows = [r for r in rows if r["experiment"].startswith(args.tag + "-") and r["status"] == "valid"]
    off = lambda r: (re.search(r"off the locked value during the repeat: (\d+) of (\d+)", r["note"]) or [None, "?", "?"])
    check = lambda r: (re.search(r"byte-identical to the plain call on (\d+) of (\d+) inputs, max abs diff ([^ ]+)\.", r["note"]))

    print("| run_id | latency.py | Engine | Model-only medyan (ms) | Graph'lı model-only medyan (ms) | End-to-end medyan (ms) | "
          "Bellek (MB) | Saat kilitten sapan örnek |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        o = off(r)
        side = "master" if r["experiment"].endswith("-master") else "graph"
        print(f"| `{r['run_id']}` | {side} | {r['precision']} | {num(r['lat_model_median_ms'])} | {num(r.get('lat_model_graph_median_ms'))} | "
              f"{num(r['lat_e2e_median_ms'])} | {num(r['gpu_mem_mb'], 0)} | {o[1]}/{o[2]} |")

    fp16 = [r for r in rows if r["precision"] == "fp16"]
    side = {s: [r for r in fp16 if r["experiment"].endswith(s)] for s in ("-master", "-graph")}
    print("\n| FP16, 640, batch 1 | master | graph | Fark |")
    print("|---|---:|---:|---:|")
    for k, name in (("lat_model_median_ms", "Model-only, tekrarların medyanı (ms)"), ("lat_e2e_median_ms", "End-to-end, tekrarların medyanı (ms)")):
        a, b = median(r[k] for r in side["-master"]), median(r[k] for r in side["-graph"])
        print(f"| {name} | {num(a)} | {num(b)} | {pct(b, a)} |")
    r1 = {s: [r for r in v if r["run_id"].endswith("_r1")] for s, v in side.items()}
    a, b = median(r["gpu_mem_mb"] for r in r1["-master"]), median(r["gpu_mem_mb"] for r in r1["-graph"])
    print(f"| Bellek, tekrar 1'lerin medyanı (MB) | {num(a, 0)} | {num(b, 0)} | {pct(b, a)} |")
    g = median(r["lat_model_graph_median_ms"] for r in side["-graph"])
    print(f"\nGraph'lı model-only, tekrarların medyanı: {num(g)} ms, aynı koşuların graph'sız model-only'sine göre "
          f"{pct(g, median(r['lat_model_median_ms'] for r in side['-graph']))}.")

    print("\n| Koşu grubu | Engine | Byte byte aynı girdi | En büyük fark |")
    print("|---|---|---:|---:|")
    seen = set()
    for r in rows:
        c = check(r)
        group = r["run_id"].rsplit("_r", 1)[0]
        if c and group not in seen:
            seen.add(group)
            print(f"| `{group}` | {r['precision']} | {c[1]}/{c[2]} | {c[3]} |")


if __name__ == "__main__":
    main()
