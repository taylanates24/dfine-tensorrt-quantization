"""Build the FP8 / INT8 / FP16 mixed Q/DQ models of the FP8 phase from two ModelOpt models, without calibrating again.

ModelOpt's ONNX quantizer has one quantize_mode per call, so a graph with FP8 and INT8 regions cannot come out of one
call. Both bases come from the same FP32 ONNX file and the same 500 calibration images (FP8: scripts/fp8_quantize.py,
INT8: scripts/d2_quantize.py, the D2 entropy-500 model), and their graphs are identical once the Q/DQ nodes are left
out (checked here). A mixed model is then put together node by node:

  1. d2_derive.derive() takes the Q/DQ pairs away from the nodes that are not in a kind's kept set, in each base, with
     ModelOpt's own rule (a pair stays when a kept node reads it). The result is that kind's model of the configuration.
  2. The template is the base graph without any Q/DQ ("raw", FP16). A kept node reads its inputs from its kind's model.
     Another node reads from the model that has a Q/DQ pair on that input (the block's kind if both have one).
  3. Where that model reads a DequantizeLinear output, the Q/DQ pair (with its scales and zero points, renamed with a
     prefix) is copied into the template. The scales are the bases' scales, so nothing changes in the INT8 part compared
     with D2 final, and nothing in the FP8 part compared with the FP8 base.

Kept sets (names of the quantized nodes of each kind):
  BB     /model/backbone/
  ATT    self-attention MatMuls, .*self_attn/MatMul_[34]$ (the two batched MatMuls of attention)
  COORD  box coordinate arithmetic, the D2 final patterns (decoder Add/Clip, cross_attn Add/Mul_n)

  fp8-full         FP8 base nodes without COORD
  fp8-full-coord   all FP8 base nodes (coordinates FP8 too)
  fp8-fp16         FP8 base nodes without BB, ATT, COORD
  fp8-int8         FP8: BB and ATT of the FP8 base; INT8: the 150 nodes of D2 final (encoder and decoder, no ATT, no COORD)
  fp8-int8-fp16    FP8: ATT; INT8: the 150 nodes of D2 final
  fp8-bb           diagnosis: fp8-full without FP8 attention MatMuls (backbone, encoder, decoder FP8, ATT and COORD FP16)
  fp8-attn         diagnosis: fp8-fp16 with FP8 attention MatMuls (encoder, decoder, ATT FP8, backbone and COORD FP16)

Writes engines/FP8_onnx/dfine-m_<name>.onnx and results/<experiment>_mix_<name>.json.
"""

import argparse
import copy
import hashlib
import json
import re

import onnx

import d2_derive
from common import RESULTS_DIR, ROOT, now, repo_commit

ATT = r".*self_attn/MatMul_[34]$"
COORD = [r"/model/decoder/decoder/(Add|Clip)(_\d+)?$", r".*cross_attn/(Add|Mul_\d+)$"]
BB = r"/model/backbone/"
OUT_DIR = ROOT / "engines" / "FP8_onnx"
CONFIGS = ("fp8-full", "fp8-full-coord", "fp8-fp16", "fp8-int8", "fp8-int8-fp16", "fp8-bb", "fp8-attn")


def match(name, patterns):
    return any(re.match(p, name) for p in patterns)


def block(name):
    m = re.match(r"/?model[./](\w+)", name)
    return m.group(1) if m else "other"


def kept_sets(config, fp8_nodes, int8_final):
    """(FP8 kept, INT8 kept) names for a configuration."""
    fp8 = list(dict.fromkeys(fp8_nodes))
    nocoord = [n for n in fp8 if not match(n, COORD)]
    if config == "fp8-full":
        return set(nocoord), set()
    if config == "fp8-full-coord":
        return set(fp8), set()
    if config == "fp8-fp16":
        return {n for n in nocoord if not match(n, [BB, ATT])}, set()
    if config == "fp8-bb":
        return {n for n in nocoord if not match(n, [ATT])}, set()
    if config == "fp8-attn":
        return {n for n in nocoord if not match(n, [BB])}, set()
    if config == "fp8-int8":
        return {n for n in nocoord if match(n, [BB, ATT])}, set(int8_final)
    if config == "fp8-int8-fp16":
        return {n for n in nocoord if match(n, [ATT])}, set(int8_final)
    raise SystemExit(f"unknown configuration {config}")


def producers(model):
    return {o: n for n in model.graph.node for o in n.output}


def raw_signature(model):
    """Nodes without Q/DQ: name -> (op, inputs, outputs), for the check that both bases have the same graph."""
    return {n.name: (n.op_type, tuple(n.input), tuple(n.output)) for n in model.graph.node
            if n.op_type not in ("QuantizeLinear", "DequantizeLinear")}


def toposort(model):
    """Stable topological order: a node goes out as soon as all its inputs exist, in the order of the list."""
    g = model.graph
    have = {i.name for i in g.input} | {t.name for t in g.initializer} | {""}
    pending, ordered = list(g.node), []
    while pending:
        rest = []
        for n in pending:
            if all(t in have for t in n.input):
                ordered.append(n)
                have.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(pending):
            raise SystemExit(f"cycle or missing input at {rest[0].name}")
        pending = rest
    ordered = [copy.deepcopy(n) for n in ordered]
    del g.node[:]
    g.node.extend(ordered)


def owner(name, kept8, kept4):
    """The kind a node belongs to if it is quantized, else None."""
    return "fp8" if name in kept8 else ("int8" if name in kept4 else None)


def block_owners(kept8, kept4):
    """Block -> kind with more kept nodes in it (fp8 on a tie), None for a block without kept nodes."""
    out = {}
    for b in ("backbone", "encoder", "decoder", "other"):
        n8 = sum(block(n) == b for n in kept8)
        n4 = sum(block(n) == b for n in kept4)
        out[b] = None if n8 + n4 == 0 else ("fp8" if n8 >= n4 else "int8")
    return out


def mix(raw, models, kept8, kept4):
    """Copy the Q/DQ pairs of each node's owner model into raw. models: kind -> derived model. Returns the owner of every node."""
    g = raw.graph
    block_owner = block_owners(kept8, kept4)
    derived = {k: ({n.name: n for n in m.graph.node}, producers(m), {t.name: t for t in m.graph.initializer},
                   {v.name: v for v in m.graph.value_info}) for k, m in models.items()}
    added, owners = {}, {}
    initializers = {t.name for t in g.initializer}
    for node in list(g.node):
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            continue
        own = owner(node.name, kept8, kept4)
        owners[node.name] = own
        for j, t in enumerate(node.input):
            # A quantized node reads the pair of its own kind. Another node reads a pair if the model of a kind has one on
            # this input (derive() gives that to every reader of a quantized tensor); if both kinds have one, the kind of the
            # node's block decides (fp8 if it has no kept node).
            if own:
                kinds = [own]
            else:
                kinds = [k for k in derived if derived[k][0][node.name].input[j] != t]
                if len(kinds) == 2:
                    kinds = [block_owner.get(block(node.name)) or "fp8"]
            if not kinds:
                continue
            kind = kinds[0]
            nodes, prod, inits, infos = derived[kind]
            t2 = nodes[node.name].input[j]
            if t2 == t:
                continue
            key = (kind, t2)
            if key not in added:
                dq = prod[t2]
                q = prod[dq.input[0]]
                if dq.op_type != "DequantizeLinear" or q.op_type != "QuantizeLinear" or q.input[0] != t:
                    raise SystemExit(f"{node.name} input {j}: {t2} is not a Q/DQ pair of {t}")
                pre = f"{kind}__"
                for src in (q, dq):
                    for s_ in src.input[1:]:
                        if s_ and f"{pre}{s_}" not in initializers:
                            g.initializer.append(copy.deepcopy(inits[s_]))
                            g.initializer[-1].name = f"{pre}{s_}"
                            initializers.add(f"{pre}{s_}")
                qn, dn = copy.deepcopy(q), copy.deepcopy(dq)
                qn.name, dn.name = pre + q.name, pre + dq.name
                qn.output[0], dn.output[0] = pre + q.output[0], pre + dq.output[0]
                dn.input[0] = qn.output[0]
                for n2 in (qn, dn):
                    for i in range(1, len(n2.input)):
                        if n2.input[i]:
                            n2.input[i] = pre + n2.input[i]
                g.node.extend([qn, dn])
                for name in (q.output[0], dq.output[0]):
                    if name in infos:
                        vi = copy.deepcopy(infos[name])
                        vi.name = pre + name
                        g.value_info.append(vi)
                added[key] = dn.output[0]
            node.input[j] = added[key]
    return owners, added


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", choices=CONFIGS)
    p.add_argument("--fp8-record", default="FP8_quantize_max-n500.json")
    p.add_argument("--int8-record", default="D2_quantize_entropy-n500.json")
    p.add_argument("--int8-final-record", default="D2_kademeli_quantize_encoder-decoder-noattn-nocoord-entropy-n500.json",
                   help="the INT8 D2 final model of the same size; its nodes are the INT8 kept set")
    p.add_argument("--name", help="file name part, default the configuration")
    p.add_argument("--experiment", default="FP8")
    args = p.parse_args()
    name = args.name or args.config
    rec8 = json.loads((RESULTS_DIR / args.fp8_record).read_text())
    rec4 = json.loads((RESULTS_DIR / args.int8_record).read_text())
    recf = json.loads((RESULTS_DIR / args.int8_final_record).read_text())
    if rec8["input_onnx_sha256"] != rec4["input_onnx_sha256"]:
        raise SystemExit("the two bases do not come from the same FP32 file")
    if rec8["image_list"] != rec4["image_list"] or rec8["calib_images"] != rec4["calib_images"]:
        raise SystemExit("the two bases do not use the same calibration images")
    for rec in (rec8, rec4):
        if hashlib.sha256((ROOT / rec["output"]).read_bytes()).hexdigest() != rec["output_sha256"]:
            raise SystemExit(f"{rec['output']} is not the model of its record")
    kept8, kept4 = kept_sets(args.config, rec8["nodes_selected_names"], recf["nodes_selected_names"])
    if kept4 - set(rec4["nodes_selected_names"]) or kept8 - set(rec8["nodes_selected_names"]):
        raise SystemExit("a kept node is not quantized in its base")

    base8, base4 = (onnx.load(str(ROOT / r["output"])) for r in (rec8, rec4))
    raw8, raw4 = copy.deepcopy(base8), copy.deepcopy(base4)
    d2_derive.derive(raw8, set())
    d2_derive.derive(raw4, set())
    sig8, sig4 = raw_signature(raw8), raw_signature(raw4)
    if sig8 != sig4:
        diff = [k for k in sig8.keys() | sig4.keys() if sig8.get(k) != sig4.get(k)]
        raise SystemExit(f"the bases differ without Q/DQ in {len(diff)} nodes, e.g. {diff[:5]}")
    w8 = {t.name: t.raw_data for t in raw8.graph.initializer}
    w4 = {t.name: t.raw_data for t in raw4.graph.initializer}
    if w8 != w4:
        raise SystemExit("the bases have different initializers without Q/DQ")

    models = {}
    if kept8:
        models["fp8"] = copy.deepcopy(base8)
        d2_derive.derive(models["fp8"], kept8)
    if kept4:
        models["int8"] = copy.deepcopy(base4)
        d2_derive.derive(models["int8"], kept4)
    raw = copy.deepcopy(raw4)
    owners, added = mix(raw, models, kept8, kept4)
    # drop what nobody reads (raw weights that only the copied Q nodes read stay, they are read)
    g = raw.graph
    outputs = {o.name for o in g.output}
    while True:
        used = {t for n in g.node for t in n.input} | outputs
        dead = [n for n in g.node if not used.intersection(n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    used = {t for n in g.node for t in n.input}
    for x in [x for x in g.initializer if x.name not in used]:
        g.initializer.remove(x)
    for v in [v for v in g.value_info if v.name not in used and v.name not in {o for n in g.node for o in n.output}]:
        g.value_info.remove(v)

    toposort(raw)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"dfine-m_{name}.onnx"
    onnx.save(raw, str(out))
    onnx.checker.check_model(str(out))
    q = [n for n in raw.graph.node if n.op_type == "QuantizeLinear"]
    init = {t.name: t for t in raw.graph.initializer}
    kinds = {}
    for n in q:
        kind = "fp8" if n.name.startswith("fp8__") else "int8"
        kinds[kind] = kinds.get(kind, 0) + 1
    zp_types = sorted({onnx.TensorProto.DataType.Name(init[n.input[2]].data_type) for n in q if len(n.input) > 2 and n.input[2] in init})
    record = {
        "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "config": args.config, "name": name,
        "fp8_base": args.fp8_record, "fp8_base_sha256": rec8["output_sha256"],
        "int8_base": args.int8_record, "int8_base_sha256": rec4["output_sha256"], "int8_final_record": args.int8_final_record,
        "input_onnx_sha256": rec8["input_onnx_sha256"], "image_list": rec8["image_list"], "calib_images": rec8["calib_images"],
        "calib_method_fp8": rec8["calib_method"], "calib_method_int8": rec4["calib_method"],
        "output": str(out.relative_to(ROOT)), "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "settings": f"{args.config}: FP8 nodes from {args.fp8_record}, INT8 nodes from {args.int8_record}, scales not calibrated again; "
                    f"BB, ATT and COORD patterns of scripts/fp8_mix.py",
        "fp8_nodes": len(kept8), "int8_nodes": len(kept4), "fp8_node_names": sorted(kept8), "int8_node_names": sorted(kept4),
        "qdq_pairs_by_kind": kinds, "q_zero_point_types": zp_types,
        "kept_by_block": {k: {b: sum(block(n) == b for n in s) for b in ("backbone", "encoder", "decoder")}
                          for k, s in (("fp8", kept8), ("int8", kept4))},
        "nodes_by_owner": {k: sum(v == k for v in owners.values()) for k in ("fp8", "int8", None)} | {},
        "nodes_total": len(raw.graph.node),
    }
    path = RESULTS_DIR / f"{args.experiment}_mix_{name}.json"
    path.write_text(json.dumps({**record, "nodes_by_owner": {str(k): v for k, v in record["nodes_by_owner"].items()}}, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if not k.endswith("node_names")}, indent=1))
    print(path)


if __name__ == "__main__":
    main()
