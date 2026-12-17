"""Where the bytes of a TensorRT engine file go, from the file itself and its layer dump. No new build.

  static  for every engine: file size, the weights and constants the layer dump reports (count x type size, per layer
          type, block and type), the kernel binaries (ELF images in the file), and the zero blocks: runs of at least
          64 KiB in which every byte is 0. Also checks every weight Q/DQ pair of an INT8 model: does the engine keep the
          weight as INT8 inside the layer that uses it, or is there a layer that dequantizes it at run time, and does
          the same weight sit in more than one layer. Appends to results/D4_engine_size.jsonl
  gpu     deserializes each engine and records the GPU memory it takes (cudaMemGetInfo before and after deserializing
          and after creating an execution context) and device_memory_size_v2. Uses the GPU: run it with gpu_run.sh.
          Appends to results/D4_engine_memory.jsonl

The layer dump does not name every byte of the file: what is left after weights, constants, kernels and zero blocks is
reported as "rest" (metadata, layer names, tactic data and anything else).
"""

import argparse
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common import LAYERS_DIR, RESULTS_DIR, ROOT, now, repo_commit
from d2_kademeli import layer_block
from layer_precision import layer_precision

SIZE = {"Float": 4, "Half": 2, "BFloat16": 2, "Int8": 1, "UInt8": 1, "Bool": 1, "Int32": 4, "Int64": 8, "FP8": 1}
ZERO_RUN = 1 << 16
MIB = 1 << 20

ENGINES = {
    # name: (engine run_id, ONNX it was built from, input size, batch)
    "fp32-640": ("D1_dfine-m_fp32_tf32-off_trt-build_20261216-084215", "engines/dfine-m_fp32.onnx", "640x640", 1),
    "fp16-640": ("D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515", None, "640x640", 1),
    "int8-final-640": ("D2_kademeli_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-build_20261216-223540",
                       "engines/D2_onnx/dfine-m_int8_encoder-decoder-noattn-nocoord-entropy-n500.onnx", "640x640", 1),
    "int8-final-640-build2": ("D2_kademeli_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b2_trt-build_20261216-223900", None, "640x640", 1),
    "int8-full-noattn-640": ("D2_kademeli_dfine-m_int8_tf32-on-full-noattn-entropy-n500-b1_trt-build_20261216-221121", None, "640x640", 1),
    "int8-backbone-640": ("D2_kademeli_dfine-m_int8_tf32-on-backbone-entropy-n500-b1_trt-build_20261216-205159", None, "640x640", 1),
    "int8-backbone-encoder-noattn-640": ("D2_kademeli_dfine-m_int8_tf32-on-backbone-encoder-noattn-entropy-n500-b1_trt-build_20261216-214440", None, "640x640", 1),
    "int8-encoder-noattn-640": ("D2_kademeli_dfine-m_int8_tf32-on-encoder-noattn-entropy-n500-b1_trt-build_20261216-215818", None, "640x640", 1),
    "fp16-640-bs4": ("D2_batch_dfine-m_fp16_tf32-on-autocast-bs4-b1_trt-build_20261216-230702", None, "640x640", 4),
    "fp16-640-bs8": ("D2_batch_dfine-m_fp16_tf32-on-autocast-bs8-b1_trt-build_20261216-234448", None, "640x640", 8),
    "int8-final-640-bs4": ("D2_batch_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-bs4-b1_trt-build_20261217-004104", None, "640x640", 4),
    "int8-final-640-bs8": ("D2_batch_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-bs8-b1_trt-build_20261217-005425", None, "640x640", 8),
    "fp32-1920": ("D2b_dfine-m_fp32_tf32-off-1920x1088-b1_trt-build_20261217-014911", None, "1920x1088", 1),
    "fp16-1920": ("D2b_dfine-m_fp16_tf32-on-1920x1088-autocast-b1_trt-build_20261217-015713", None, "1920x1088", 1),
    "int8-final-1920": ("D2b_dfine-m_int8_tf32-on-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-build_20261217-022943",
                        "engines/D2_onnx/dfine-m_int8_1920x1088-encoder-decoder-noattn-nocoord-entropy-n500.onnx", "1920x1088", 1),
}


D4_ENGINES = {  # name: (tag in results/D4.jsonl build rows, precision, input size); build 1 of each, added when it exists
    "fp16-640-opt5": ("autocast-opt5", "fp16", "640x640"),
    "fp16-1920-opt5": ("1920x1088-autocast-opt5", "fp16", "1920x1088"),
    "int8-final-640-opt5": ("encoder-decoder-noattn-nocoord-entropy-n500-opt5", "int8", "640x640"),
    "int8-final-1920-opt5": ("1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-opt5", "int8", "1920x1088"),
    "int8-bb-agg1-640": ("bb-agg1-encoder-decoder-noattn-nocoord-entropy-n500", "int8", "640x640"),
    "int8-bb-agg1-1920": ("1920x1088-bb-agg1-encoder-decoder-noattn-nocoord-entropy-n500", "int8", "1920x1088"),
    "int8-bb-dsagg-640": ("bb-dsagg-encoder-decoder-noattn-nocoord-entropy-n500", "int8", "640x640"),
}


def add_d4_engines():
    rows = [json.loads(x) for x in open(RESULTS_DIR / "D4.jsonl")]
    for name, (tag, precision, size) in D4_ENGINES.items():
        ids = [r["run_id"] for r in rows if f"_{precision}_tf32-on-{tag}-b1_trt-build_" in r["run_id"] and r["status"] == "valid"]
        if ids:
            record = RESULTS_DIR / f"D4_quantize_{tag}.json"
            onnx_path = json.loads(record.read_text())["output"] if precision == "int8" and record.exists() else None
            ENGINES[name] = (ids[-1], onnx_path, size, 1)


def zero_runs(data):
    """(start, length) of every run of at least ZERO_RUN zero bytes."""
    nz = np.flatnonzero(data)
    edges = np.concatenate(([-1], nz, [len(data)]))
    gaps = np.diff(edges) - 1
    i = np.flatnonzero(gaps >= ZERO_RUN)
    return [(int(edges[k] + 1), int(gaps[k])) for k in i]


def elf_images(raw):
    """Number and total size of 64-bit ELF images (CUDA kernel binaries) in the file."""
    n = total = i = 0
    while (i := raw.find(b"\x7fELF", i)) >= 0:
        if raw[i + 4] == 2 and i + 0x40 <= len(raw):
            shoff, = struct.unpack_from("<Q", raw, i + 0x28)
            entsize, count = struct.unpack_from("<HH", raw, i + 0x3A)
            size = shoff + entsize * count
            if 0 < size <= len(raw) - i and count < 4096:
                n, total, i = n + 1, total + size, i + size
                continue
        i += 4
    return n, total


def layer_data(layers):
    """Bytes of weights (Weights, Bias, Scale, Shift, Power fields) and of constants per layer type, block and type."""
    weights, consts, by_block = Counter(), Counter(), Counter()
    names = Counter()
    for x in layers:
        b = layer_block(x)
        for k in ("Weights", "Bias", "Scale", "Shift", "Power"):
            v = x.get(k)
            if isinstance(v, dict) and v.get("Count"):
                n = v["Count"] * SIZE[v["Type"]]
                weights[f"{x['LayerType']}/{v['Type']}"] += n
                by_block[f"{b}/{v['Type']}"] += n
        for t in x.get("Constants", []):
            n = int(np.prod(t["Dimensions"])) * SIZE[t["Datatype"]]
            consts[f"{x['LayerType']}/{t['Datatype']}"] += n
            by_block[f"{b}/{t['Datatype']}"] += n
            names[t["Name"]] += 1
    return weights, consts, by_block, names


def weight_qdq(onnx_path, layers):
    """Weight Q/DQ pairs of a Q/DQ model and the engine layers whose metadata names the weight's DequantizeLinear."""
    import onnx

    m = onnx.load(str(ROOT / onnx_path), load_external_data=False)
    init = {t.name: t for t in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    wq = {n.name: n for n in m.graph.node if n.op_type == "QuantizeLinear" and n.input[0] in init}
    wdq = {n.name: wq[prod[n.input[0]].name] for n in m.graph.node
           if n.op_type == "DequantizeLinear" and n.input[0] in prod and prod[n.input[0]].name in wq}
    where = defaultdict(list)
    for x in layers:
        for name in re.findall(r"\[ONNX Layer: ([^\]]+)\]", x.get("Metadata") or ""):
            where[name].append(x)
    def held(x, n, dtype):
        """How layer x holds a weight of n values as dtype: same size, several weights in one tensor, or padded."""
        sizes = [x["Weights"]["Count"]] if (x.get("Weights") or {}).get("Type") == dtype else []
        sizes += [int(np.prod(t["Dimensions"])) for t in x.get("Constants", []) if t["Datatype"] == dtype and "dconst" in t["Name"]
                  and len(t["Dimensions"]) >= 2 and int(np.prod(t["Dimensions"])) >= n]
        if n in sizes:
            return "same size"
        if any(s % n == 0 for s in sizes):
            return "merged with other weights"
        return "padded" if sizes else None

    kinds, how, several, other = Counter(), Counter(), [], []
    for dq, q in wdq.items():
        ls = where.get(dq, [])
        n = int(np.prod(init[q.input[0]].dims))
        for x in ls:
            kinds[f"{x['LayerType']} {layer_precision(x)}"] += 1
        int8 = [(x, h) for x in ls if (h := held(x, n, "Int8"))]
        if int8:
            how[f"INT8, {int8[0][1]}"] += 1
            if len(int8) > 1:
                several.append({"dq": dq, "layers": [x["Name"][:120] for x, _ in int8]})
            continue
        half = [(x, h) for x in ls if (h := held(x, n, "Half"))]
        how["FP16 constant (dequantized at build time)" if half else "not found"] += 1
        other.append({"dq": dq, "dims": list(init[q.input[0]].dims), "held_as_fp16": bool(half),
                      "layers": [(x["LayerType"], layer_precision(x), x["Name"][:120],
                                  [(t["Datatype"], t["Dimensions"]) for t in x.get("Constants", [])]) for x in ls]})
    q_bytes = sum(int(np.prod(init[q.input[0]].dims)) for q in wq.values())
    return {"weight_qdq_pairs": len(wdq), "weight_int8_bytes_expected": q_bytes, "how_weights_are_held": dict(how),
            "weights_held_as_int8_in_several_layers": several, "weights_not_held_as_int8": other,
            "layers_naming_a_weight_dq": dict(kinds)}


def onnx_weight_bytes(onnx_path):
    import onnx

    m = onnx.load(str(ROOT / onnx_path), load_external_data=False)
    out = Counter()
    for t in m.graph.initializer:
        out[onnx.helper.tensor_dtype_to_np_dtype(t.data_type).name] += int(np.prod(t.dims)) * onnx.helper.tensor_dtype_to_np_dtype(t.data_type).itemsize
    return dict(out)


def static(names):
    with open(RESULTS_DIR / "D4_engine_size.jsonl", "a") as f:
        for name in names:
            run_id, onnx_path, size, batch = ENGINES[name]
            path = ROOT / "engines" / f"{run_id}.engine"
            raw = path.read_bytes()
            data = np.frombuffer(raw, np.uint8)
            runs = zero_runs(data)
            layers = json.loads((LAYERS_DIR / f"{run_id}.json").read_text())["Layers"]
            weights, consts, by_block, cnames = layer_data(layers)
            n_elf, elf_bytes = elf_images(raw)
            names_at = [m.start() for m in re.finditer(rb"/model/", raw)]
            zero = sum(n for _, n in runs)
            row = {
                "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "name": name, "engine": run_id,
                "input": size, "batch": batch, "file_bytes": len(raw), "zero_bytes_all": int((data == 0).sum()),
                "zero_blocks": [{"offset": s, "bytes": n} for s, n in runs], "zero_block_bytes": zero,
                "weights_bytes": dict(weights), "constants_bytes": dict(consts), "weights_and_constants_per_block": dict(by_block),
                "constant_names_in_several_layers": sum(v > 1 for v in cnames.values()),
                "elf_images": n_elf, "elf_bytes": elf_bytes,
                "last_layer_name_offset": names_at[-1] if names_at else None,
                "rest_bytes": len(raw) - zero - sum(weights.values()) - sum(consts.values()) - elf_bytes,
                "status": "valid",
            }
            if onnx_path:
                row["onnx"] = onnx_path
                row["onnx_initializer_bytes"] = onnx_weight_bytes(onnx_path)
                if "int8" in name:
                    row["weight_qdq"] = weight_qdq(onnx_path, layers)
            f.write(json.dumps(row) + "\n")
            print(f"{name:34s} file {len(raw) / MIB:6.1f} MiB  zero blocks {zero / MIB:6.1f} ({len(runs)})  "
                  f"weights {sum(weights.values()) / MIB:5.1f}  constants {sum(consts.values()) / MIB:5.1f}  "
                  f"kernels {elf_bytes / MIB:4.1f} ({n_elf})  rest {row['rest_bytes'] / MIB:5.1f}  "
                  f"blocks {[round(n / MIB, 2) for _, n in sorted(runs, key=lambda r: -r[1])[:8]]}")
            if "weight_qdq" in row:
                w = row["weight_qdq"]
                print("   weight Q/DQ", w["weight_qdq_pairs"], w["how_weights_are_held"],
                      "as INT8 in several layers", len(w["weights_held_as_int8_in_several_layers"]))


def gpu(names):
    import tensorrt as trt
    import torch

    torch.cuda.init()
    with open(RESULTS_DIR / "D4_engine_memory.jsonl", "a") as f:
        for name in names:
            run_id = ENGINES[name][0]
            raw = (ROOT / "engines" / f"{run_id}.engine").read_bytes()
            torch.cuda.synchronize()
            free0, total = torch.cuda.mem_get_info()
            engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(raw)
            torch.cuda.synchronize()
            free1, _ = torch.cuda.mem_get_info()
            ctx = engine.create_execution_context()
            torch.cuda.synchronize()
            free2, _ = torch.cuda.mem_get_info()
            row = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "name": name, "engine": run_id,
                   "file_bytes": len(raw), "deserialize_bytes": free0 - free1, "context_bytes": free1 - free2,
                   "device_memory_size_v2": engine.device_memory_size_v2,
                   "method": "torch.cuda.mem_get_info (cudaMemGetInfo) before and after; whole-device numbers, "
                             "the CUDA allocator works in 2 MiB pages", "status": "valid"}
            f.write(json.dumps(row) + "\n")
            print(f"{name:34s} file {len(raw) / MIB:6.1f}  after deserialize +{row['deserialize_bytes'] / MIB:6.1f}  "
                  f"after context +{row['context_bytes'] / MIB:6.1f}  device_memory_size_v2 {engine.device_memory_size_v2 / MIB:6.1f} MiB")
            del ctx, engine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["static", "gpu"])
    p.add_argument("--names", nargs="+", default=list(ENGINES))
    p.add_argument("--with-d4", action="store_true", help="add the D4 engines that exist (D4_ENGINES)")
    args = p.parse_args()
    if args.with_d4:
        add_d4_engines()
        if args.names == list(ENGINES)[:15]:
            args.names = list(ENGINES)
    (static if args.step == "static" else gpu)(args.names)


if __name__ == "__main__":
    main()
