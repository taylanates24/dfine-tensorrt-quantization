"""Reformat layers of an engine: between which layers they sit, what they change, and how long they take.

A Reformat layer copies a tensor into another memory layout or another type. Neighbours come from the tensor names in
the layer dump, times from the newest valid row of results/D2_kademeli_profile.jsonl. Kinds:
  quantize     FP16 or FP32 in, INT8 out      dequantize   INT8 in, FP16 or FP32 out     an INT8/FP16 border
  layout       same type, another memory layout
Generated (kgen) layers can also convert types inside. They are counted apart, because their time holds other work too.
Writes results/D2_reformat.json and prints Markdown tables.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from statistics import median

from common import LAYERS_DIR, RESULTS_DIR
from d2_kademeli import jsonl, layer_block
from layer_precision import INDEX_TYPES, layer_precision, tensor_type


def types(ts):
    return {tensor_type(t) for t in ts} - set(INDEX_TYPES)


def onnx_label(layer):
    names = re.findall(r"\[ONNX Layer: ([^\]]+)\]", layer.get("Metadata") or "")
    real = [n for n in names if not re.search(r"(Quantize|Dequantize)Linear$", n)] or names
    return (real[-1] if real else layer["Name"][:90]).replace("/model/", "")


def analyze(engine, times):
    run_id = engine.split("/")[-1].removesuffix(".engine")
    layers = [x for x in json.loads((LAYERS_DIR / f"{run_id}.json").read_text())["Layers"] if layer_precision(x) not in ("sync", "noop")]
    makes, reads = {}, defaultdict(list)
    for x in layers:
        for t in x["Outputs"]:
            makes[t["Name"]] = x
        for t in x["Inputs"]:
            reads[t["Name"]].append(x)
    found, inside = [], 0
    for x in layers:
        a, b = types(x["Inputs"]), types(x["Outputs"])
        if x["LayerType"] != "Reformat":
            inside += x["LayerType"] == "kgen" and "Int8" in a | b and len(a | b) > 1
            continue
        kind = "quantize" if "Int8" in b and "Int8" not in a else "dequantize" if "Int8" in a and "Int8" not in b else "layout"
        before = [makes[t["Name"]] for t in x["Inputs"] if t["Name"] in makes]
        after = [r for t in x["Outputs"] for r in reads[t["Name"]]]
        found.append({"layer": x["Name"], "kind": kind, "types": f"{'+'.join(sorted(a))} -> {'+'.join(sorted(b))}",
                      "block": layer_block(x if layer_block(x) != "other" else (after or before or [x])[0]),
                      "from": [onnx_label(y) for y in before] or ["(input)"], "to": [onnx_label(y) for y in after] or ["(output)"],
                      "from_precision": [layer_precision(y) for y in before], "to_precision": [layer_precision(y) for y in after],
                      "ms": times.get(x["Name"])})
    return {"engine": engine, "reformats": found, "kgen_layers_that_convert_int8": inside, "engine_ms": sum(times.values())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--top", type=int, default=0, help="also list the slowest reformats of build 1")
    args = p.parse_args()
    rows = {r["engine"]: r for r in jsonl("D2_kademeli_profile.jsonl") if r["status"] == "valid"}
    out = []
    for engine, r in rows.items():
        out.append(analyze(engine, {x["layer"]: x["ms"] for x in r["layers"]}))
    (RESULTS_DIR / "D2_reformat.json").write_text(json.dumps(out, indent=1) + "\n")
    groups = defaultdict(list)
    for e in out:
        m = re.search(r"tf32-on-(.+?)(?:-b\d)?_trt-build", e["engine"])
        bs = re.search(r"-bs\d", m.group(1))
        groups["FP16 referansı" + (bs.group(0) if bs else "") if "_fp16_" in e["engine"] else m.group(1)].append(e)
    f = lambda v, n=3: f"{v:.{n}f}".replace(".", ",")
    print("| Yapılandırma | Reformat layer | quantize | dequantize | yalnızca yerleşim | Reformat süresi (ms) | Layer toplamındaki payı | "
          "quantize + dequantize (ms) | Backbone (ms) | Encoder (ms) | Decoder (ms) | INT8 çeviren kgen layer |")
    print("|---|" + "---:|" * 11)
    for name, es in groups.items():
        med = lambda fn: median(fn(e) for e in es)
        ms = lambda e, test=lambda x: True: sum(x["ms"] or 0 for x in e["reformats"] if test(x))
        n = lambda k: f"{med(lambda e: sum(x['kind'] == k for x in e['reformats'])):g}"
        print(f"| {name} | {med(lambda e: len(e['reformats'])):g} | {n('quantize')} | {n('dequantize')} | {n('layout')} | {f(med(ms))} | "
              f"%{f(100 * med(lambda e: ms(e) / e['engine_ms']), 1)} | {f(med(lambda e: ms(e, lambda x: x['kind'] != 'layout')))} | "
              + " | ".join(f(med(lambda e, b=b: ms(e, lambda x: x["block"] == b))) for b in ("backbone", "encoder", "decoder"))
              + f" | {med(lambda e: e['kgen_layers_that_convert_int8']):g} |")
    if args.top:
        for name, es in groups.items():
            print(f"\n{name}, build 1")
            print(Counter((x["block"], x["kind"]) for x in es[0]["reformats"]))
            for x in sorted(es[0]["reformats"], key=lambda x: -(x["ms"] or 0))[: args.top]:
                print(f"  {f(x['ms'] or 0, 4)} {x['kind']:10s} {x['types']:14s} {x['from'][0][-60:]} [{'/'.join(x['from_precision'])}] -> {x['to'][0][-60:]} [{'/'.join(x['to_precision'])}]")


if __name__ == "__main__":
    main()
