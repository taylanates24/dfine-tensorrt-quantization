"""Block by block INT8: backbone, then backbone + encoder, then the decoder too.

  blocks   results/D2_kademeli_blocks.json: the block of every ONNX node and the INT8 nodes of every variant
  gate     exit code 1 if the mAP of --tag in TensorRT is more than --limit points below ONNX Runtime's
  round    latency of the FP16 reference and every build of --tags in turn, in one session
  table    Markdown tables for the report, for --tags
  profile  mean time of every engine layer (IProfiler, 200 runs, locked clock), summed per block and precision.
           IProfiler runs layer by layer, so the sum is larger than the latency of the engine. Use it for shares and
           for the same block in two engines. Appends to results/D2_kademeli_profile.jsonl

A node belongs to the block its D-FINE module name starts with: /model/backbone/, /model/encoder/, /model/decoder/.
The convolutions between backbone and encoder are model.encoder.input_proj in D-FINE, so they belong to the encoder.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from statistics import median

from common import RESULTS_DIR, ROOT, now

BLOCKS = ("backbone", "encoder", "decoder")
EXCLUDE = {"backbone": ["/model/encoder/", "/model/decoder/"], "backbone-encoder": ["/model/decoder/"]}


def block(name):
    m = re.match(r"/?model[./](\w+)", name)
    return m.group(1) if m and m.group(1) in BLOCKS else "other"


def jsonl(name):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def blocks():
    import onnx

    g = onnx.load(str(ROOT / "engines/dfine-m_fp32.onnx"), load_external_data=False).graph
    nodes = {n.name: {"op": n.op_type, "block": block(n.name)} for n in g.node if n.op_type != "Constant"}
    out = {"date": now().isoformat(timespec="seconds"), "rule": __doc__.split("\n\n")[-1].strip(),
           "nodes_per_block": dict(Counter(v["block"] for v in nodes.values())),
           "nodes_without_block": [k for k, v in nodes.items() if v["block"] == "other"], "variants": {}}
    for path in sorted(RESULTS_DIR.glob("D2_kademeli_quantize_*.json")):
        d = json.loads(path.read_text())
        names = sorted(set(d["nodes_selected_names"]))
        out["variants"][path.stem.removeprefix("D2_kademeli_quantize_")] = {
            "settings": d["settings"], "int8_nodes": len(names), "int8_nodes_per_block": dict(Counter(map(block, names))),
            "int8_nodes_per_op": dict(Counter(nodes[n]["op"] for n in names if n in nodes).most_common()),
            "int8_node_names": names}
    out["node_blocks"] = nodes
    (RESULTS_DIR / "D2_kademeli_blocks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("node_blocks", "variants")}, indent=1))
    print({k: (v["int8_nodes"], v["int8_nodes_per_block"]) for k, v in out["variants"].items()})


def accuracy(tag):
    """(TensorRT row, ONNX Runtime row) of a variant, the newest valid ones."""
    trt = [r for r in jsonl("D2_kademeli.jsonl") if f"tf32-on-{tag}-b1_trt-eval_" in r["run_id"] and r["status"] == "valid"]
    ort = [r for r in jsonl("D2_kademeli_ort.jsonl") if r["onnx"].endswith(f"_{tag}.onnx") and r.get("status") != "invalid"]
    return trt[-1] if trt else None, ort[-1] if ort else None


def gate(tag, limit):
    t, o = accuracy(tag)
    gap = (o["map50_95"] - t["map50_95"]) * 100
    print(f"{tag}: TensorRT {t['map50_95']:.4f}, ONNX Runtime {o['map50_95']:.4f}, gap {gap:.3f} points")
    raise SystemExit(int(gap > limit))


def layer_block(layer):
    names = re.findall(r"\[ONNX Layer: ([^\]]+)\]", layer.get("Metadata") or "") or [layer["Name"]]
    found = Counter(b for b in (block(re.sub(r"^.*?(/model/)", r"\1", n)) for n in names) if b != "other")
    return found.most_common(1)[0][0] if found else "other"


def profile_engines(engines, iters, out="D2_kademeli_profile.jsonl"):
    import tensorrt as trt

    from gpu_clock import check_lock
    from layer_precision import inspect, layer_precision, profile

    locked, evidence = check_lock(2505)
    if not locked:
        raise SystemExit(f"clock is not locked: {evidence}")
    for path in engines:
        engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine((ROOT / path).read_bytes())
        layers = {x["Name"]: x for x in inspect(engine)["Layers"]}
        times = profile(engine, iters, 50)
        per_block, per_class, table = defaultdict(float), defaultdict(lambda: defaultdict(float)), []
        for name, ms in times.items():
            x = layers.get(name)
            b, c = (layer_block(x), layer_precision(x)) if x else ("other", "unmatched")
            per_block[b] += ms
            per_class[b][c] += ms
            table.append({"layer": name, "block": b, "precision": c, "type": x["LayerType"] if x else None, "ms": ms})
        row = {"date": now().isoformat(timespec="seconds"), "engine": str(path), "iters": iters, "clock_mode": "locked",
               "lock_gr_mhz": 2505, "total_ms": sum(times.values()), "block_ms": dict(per_block),
               "block_precision_ms": {k: dict(v) for k, v in per_class.items()}, "layers": table, "status": "valid"}
        with open(RESULTS_DIR / out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(path, f"total {row['total_ms']:.3f} ms", {k: round(v, 3) for k, v in per_block.items()})


FP16_EVAL = "D1_dfine-m_fp16_tf32-on-autocast_trt-eval_20261216-085134"
FP16_BUILDS = ("tf32-on-autocast_trt-latency_", "tf32-on-autocast-wsl2-b1_trt-latency_", "tf32-on-autocast-wsl2-b2_trt-latency_")


def latency_stats(rows):
    """Per build the median of its repeats, then (median, smallest, largest) over the builds. Newest session of a build."""
    sessions = defaultdict(list)
    for r in rows:
        sessions[r["run_id"].rsplit("_r", 1)[0]].append((r["lat_model_median_ms"], r["lat_e2e_median_ms"]))
    builds = {re.sub(r"_\d{8}-\d{6}$", "", k): v for k, v in sorted(sessions.items(), key=lambda x: x[0][-15:])}
    per = [[median(v[i] for v in b) for b in builds.values()] for i in (0, 1)]
    return len(builds), [(median(x), min(x), max(x)) for x in per]


def final_round(tags):
    """Latency of the FP16 engines and of every build of the tags in turn, in one session. The caller holds the GPU lock."""
    import subprocess
    import sys

    def run(*cmd):
        print(now().strftime("%H:%M:%S"), " ".join(cmd), flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

    for i in (1, 2, 3):
        run("scripts/latency.py", "--backend", "tensorrt", "--engine", fp16_engines()[i - 1], "--experiment", "D2_kademeli", "--precision",
            "fp16", "--tf32", "on", "--clock-mode", "locked", "--lock-mhz", "2505", "--note", "FP16 reference, measured in turn with the INT8 builds.")
        for tag in tags:
            run("scripts/d2_engine.py", "latency", "--experiment", "D2_kademeli", "--method", "entropy", "--images", "500", "--tag", tag, "--index", str(i))


def fp16_engines():
    """The three FP16 engines of the reference: the D1 engine and the two WSL2 builds of D1b."""
    names = [r["run_id"] for r in jsonl("D1b.jsonl") if "_fp16_tf32-on-autocast-wsl2-b" in r["run_id"] and "_trt-build_" in r["run_id"] and r["status"] == "valid"]
    return ["engines/D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515.engine", *(f"engines/{n}.engine" for n in names[:2])]


def fp16_reference():
    m = next(r["map50_95"] for r in jsonl("D1.jsonl") if r["run_id"] == FP16_EVAL)
    own = [r for r in jsonl("D2_kademeli.jsonl") if r["precision"] == "fp16" and r["status"] == "valid" and r["lat_model_median_ms"] is not None]
    if own:
        return m, *latency_stats(own)
    rows = [r for r in jsonl("D1b.jsonl") if r["env"] == "wsl2" and r["status"] == "valid" and r["clock_mode"] == "locked"
            and r["lat_model_median_ms"] is not None and r["precision"] == "fp16" and any(b in r["run_id"] for b in FP16_BUILDS)]
    return m, *latency_stats(rows)


def block_times(pattern):
    rows = [r for r in jsonl("D2_kademeli_profile.jsonl") if r["status"] == "valid" and re.search(pattern, r["engine"])]
    newest = {r["engine"]: r for r in rows}.values()
    return {b: median(r["block_ms"].get(b, 0) for r in newest) for b in BLOCKS} if newest else None


def int8_share(tag):
    from common import LAYERS_DIR
    from layer_precision import layer_precision

    r = next((r for r in jsonl("D2_kademeli.jsonl") if f"tf32-on-{tag}-b1_trt-build_" in r["run_id"] and r["status"] == "valid"), None)
    if not r:
        return None
    c = Counter(layer_precision(x) for x in json.loads((LAYERS_DIR / f"{r['run_id']}.json").read_text())["Layers"])
    total = sum(v for k, v in c.items() if k not in ("sync", "noop"))
    return sum(v for k, v in c.items() if "Int8" in k) / total, c["Int8"] / total


def table(tags):
    """The main table of the report and the time per block, in Markdown."""
    f = lambda v, n=4: "eksik" if v is None else f"{v:.{n}f}".replace(".", ",")
    ref_map, n, (model, e2e) = fp16_reference()
    print("| Yapılandırma | INT8 node | mAP50-95 (TensorRT) | FP16'ya fark (puan) | mAP50-95 (ONNX Runtime) | TensorRT − ONNX Runtime (puan) | "
          "Model-only (ms) [build aralığı] | End-to-end (ms) [build aralığı] | FP16'ya göre süre | INT8 içeren layer (yalnızca INT8) | Kabul |")
    print("|---|" + "---:|" * 10)
    span = lambda s: f"{f(s[0], 3)} [{f(s[1], 3)}–{f(s[2], 3)}]"
    print(f"| FP16 referansı | 0 | {f(ref_map)} | 0 | | | {span(model)} | {span(e2e)} | 0 | | |")
    for tag in tags:
        t, o = accuracy(tag)
        rows = [r for r in jsonl("D2_kademeli.jsonl") if f"tf32-on-{tag}-b" in r["run_id"] and "_trt-latency_" in r["run_id"] and r["status"] == "valid"]
        nb, (m, e) = latency_stats(rows) if rows else (0, (None, None))
        share = int8_share(tag)
        gap = (t["map50_95"] - ref_map) * 100 if t else None
        change = (m[0] / model[0] - 1) * 100 if m else None
        ok = "eksik" if gap is None or change is None else (
            "evet" if gap >= -0.5 and change <= -10 else "hayır: " + " ve ".join(
                x for x, bad in (("doğruluk", gap < -0.5), ("hız", change > -10)) if bad))
        if ok == "eksik" and gap is not None and gap < -0.5:
            ok = "hayır: doğruluk"
        record = json.loads((RESULTS_DIR / f"D2_kademeli_quantize_{tag}.json").read_text())
        print(f"| {tag} | {len(set(record['nodes_selected_names']))} | {f(t and t['map50_95'])} | {f(gap, 2)} | {f(o and o['map50_95'])} | "
              f"{f((t['map50_95'] - o['map50_95']) * 100 if t and o else None, 2)} | "
              f"{span(m) if m else 'ölçülmedi'} | {span(e) if e else 'ölçülmedi'} | {'ölçülmedi' if change is None else '%' + f(change, 1)} | "
              f"{'eksik' if not share else '%' + f(share[0] * 100, 1) + ' (%' + f(share[1] * 100, 1) + ')'} | {ok} |")
    print("\n| Yapılandırma | Backbone (ms) | Encoder (ms) | Decoder (ms) |\n|---|---:|---:|---:|")
    for name, pat in [("FP16 referansı", r"D1b?_dfine-m_fp16"), *((t, rf"tf32-on-{re.escape(t)}-b\d_") for t in tags)]:
        b = block_times(pat)
        print(f"| {name} | " + " | ".join(f(b[x], 3) if b else "ölçülmedi" for x in BLOCKS) + " |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["blocks", "gate", "profile", "table", "round"])
    p.add_argument("--tag")
    p.add_argument("--tags", nargs="+", default=[], help="table rows")
    p.add_argument("--limit", type=float, default=0.5)
    p.add_argument("--engines", nargs="+", default=[])
    p.add_argument("--iters", type=int, default=200)
    args = p.parse_args()
    if args.step == "blocks":
        blocks()
    elif args.step == "gate":
        gate(args.tag, args.limit)
    elif args.step == "round":
        final_round(args.tags)
    elif args.step == "table":
        table(args.tags)
    else:
        engines = list(args.engines)
        if args.tag:
            engines += [f"engines/{r['run_id']}.engine" for r in jsonl("D2_kademeli.jsonl")
                        if re.search(rf"tf32-on-{re.escape(args.tag)}-b\d_trt-build_", r["run_id"]) and r["status"] == "valid"]
        profile_engines(engines, args.iters)


if __name__ == "__main__":
    main()
