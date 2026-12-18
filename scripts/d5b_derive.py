# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5b: the INT8 models of D5 with the score path of the head in float, without calibrating again. Main environment, CPU.

  python scripts/d5b_derive.py [--dry-run]

D5 found that ModelOpt puts Q/DQ pairs on the score path of YOLO26m's head (model.23), and that at 1088x1920 their
scale caps every score at 0.333 (results/D5_head_scales.json). The cause: with no op_types_to_quantize, ModelOpt quantizes
the op types of ONNX Runtime's QDQ registry, which has TopK, Flatten and GatherElements, so the inputs of /model.23/TopK,
/model.23/Flatten and /model.23/TopK_1 get Q/DQ.

Paths, traced on the FP32 model from the head's last convolutions forward to the graph output:
  score  from the class convolutions (one2one_cv3.*) through the Sigmoid, the top-k selection and the gathers to output0
  box    from the box convolutions (one2one_cv2.*) through the anchor and stride arithmetic to output0
  The two meet in /model.23/Concat_3 (boxes and scores in one tensor) and part again in /model.23/Split. Tensors after
  the Concat that carry both are listed under both paths.
Variants, for both recipes (entropy, ultralytics) and both sizes, from their n500 models of D5:
  +score-fp16  every Q/DQ pair whose QuantizeLinear reads a score-path tensor is taken away; the DequantizeLinear's readers
               read the float tensor again. All other Q/DQ and every scale stay as they are.
  +head-fp16   the same for the box path too; made only if the box path has a Q/DQ pair (D5b's prompt).
Names: int8-<recipe>+score-fp16. They are the recipe plus a correction, not the recipe itself.

Checks: only the listed pairs are gone, the remaining quantized tensors and their scales equal the source model's,
the model passes onnx.checker. ModelOpt is not called, so the shared files are only read.
Writes engines/D5/yolo26m_<HxW>_int8-<recipe>+score-fp16-n500.onnx and results/D5b_derive.json.
"""

import argparse
import hashlib
import json

import onnx
import onnx.numpy_helper

from common import RESULTS_DIR, ROOT, now, repo_commit
from d2_derive import compare
from d5_quantize import summary
from d5_yolo import CALIB_IMAGES, onnx_path, tag

RECIPES = ("entropy", "ultralytics")
HEAD = "/model.23/"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forward(graph, seeds, blocked=()):
    """Every tensor reachable from seeds, following the nodes, in graph order, never entering a blocked tensor."""
    reach = set(seeds)
    order = list(seeds)
    for n in graph.node:  # ONNX graphs are topologically sorted
        if any(i in reach for i in n.input):
            for o in n.output:
                if o not in reach and o not in blocked:
                    reach.add(o)
                    order.append(o)
    return order


def paths(fp32):
    g = fp32.graph
    out = {o.name for o in g.output}
    last = lambda branch: [n.output[0] for n in g.node if n.op_type == "Conv" and n.name.startswith(f"{HEAD}{branch}")
                           and n.name.split("/")[3].count(".") == 2 and n.name.split("/")[3].endswith(".2")]
    score_seeds, box_seeds = last("one2one_cv3"), last("one2one_cv2")
    if len(score_seeds) != 3 or len(box_seeds) != 3:
        raise SystemExit(f"head convolutions not found: {score_seeds} {box_seeds}")
    producer = {o: n for n in g.node for o in n.output}
    # the Split that parts boxes (4 channels) and class scores again after /model.23/Concat_3
    split = [n for n in g.node if n.op_type == "Split" and n.name == f"{HEAD}Split"]
    consts = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
    inits = {i.name: i for i in g.initializer}
    sizes = None
    if split and len(split[0].input) > 1:
        src = split[0].input[1]
        arr = onnx.numpy_helper.to_array(inits[src]) if src in inits else onnx.numpy_helper.to_array(consts[src].attribute[0].t)
        sizes = [int(x) for x in arr]
    if not split or not sizes or sizes[0] != 4:
        raise SystemExit(f"{HEAD}Split with sizes [4, classes] not found: {sizes}")
    box_half, score_half = split[0].output
    score, box = forward(g, score_seeds, {box_half}), forward(g, box_seeds, {score_half})
    for p in (score, box):
        if not out & set(p):
            raise SystemExit("a path does not reach the graph output")
    describe = lambda p: [{"tensor": t, "producer": producer[t].name if t in producer else None,
                           "op": producer[t].op_type if t in producer else None} for t in p]
    return {"score_seeds": score_seeds, "box_seeds": box_seeds, "split": {"node": split[0].name, "sizes": sizes,
            "box_half": box_half, "score_half": score_half}, "score": describe(score), "box": describe(box)}


def strip(model, tensors):
    """Take away the Q/DQ pairs whose QuantizeLinear reads one of tensors. Returns the tensors that had one."""
    g = model.graph
    readers = {}
    for n in g.node:
        for i in n.input:
            readers.setdefault(i, []).append(n)
    gone, done = [], []
    for q in [n for n in g.node if n.op_type == "QuantizeLinear" and n.input[0] in tensors]:
        dqs = [n for n in readers.get(q.output[0], []) if n.op_type == "DequantizeLinear"]
        if len(dqs) != len(readers.get(q.output[0], [])):
            raise SystemExit(f"{q.name}: QuantizeLinear read by something else than a DequantizeLinear")
        for dq in dqs:
            for r in readers.get(dq.output[0], []):
                r.input[:] = [q.input[0] if i == dq.output[0] else i for i in r.input]
            gone.append(dq)
        gone.append(q)
        done.append(q.input[0])
    for n in gone:
        g.node.remove(n)
    return done


def qdq_inputs(model):
    return {n.input[0] for n in model.graph.node if n.op_type == "QuantizeLinear"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    rows = []
    for size in ("640", "1920"):
        fp32 = onnx.load(str(onnx_path(size, "fp32")), load_external_data=False)
        path = paths(fp32)
        score_t = {x["tensor"] for x in path["score"]}
        box_t = {x["tensor"] for x in path["box"]}
        for recipe in RECIPES:
            rec = json.loads((RESULTS_DIR / f"D5_quantize_{recipe}_{tag(size)}_n{CALIB_IMAGES}.json").read_text())
            source = ROOT / rec["output"]
            if sha(source) != rec["output_sha256"]:
                raise SystemExit(f"{source} is not the file of its record")
            base = onnx.load(str(source))
            q = qdq_inputs(base)
            score_q = [t for t in (x["tensor"] for x in path["score"]) if t in q]
            box_q = [t for t in (x["tensor"] for x in path["box"]) if t in q]
            variants = [("score-fp16", score_t)] + ([("head-fp16", score_t | box_t)] if box_q else [])
            row = {"recipe": recipe, "size": tag(size), "source": rec["output"], "source_sha256": rec["output_sha256"],
                   "score_path_qdq": score_q, "box_path_qdq": box_q, "head_fp16_made": bool(box_q), "variants": []}
            for name, tensors in variants:
                model = onnx.load(str(source))
                done = strip(model, tensors)
                left = qdq_inputs(model)
                scales = compare(base, model)
                checks = {"stripped_equal_listed": sorted(done) == sorted(t for t in q if t in tensors),
                          "left_equal_source_minus_stripped": left == q - set(done),
                          "different_scales_from_source": scales["different_scales"], "only_in_derived": scales["only_in_second"],
                          "quantized_tensors_source_derived": scales["quantized_tensors"]}
                ok = checks["stripped_equal_listed"] and checks["left_equal_source_minus_stripped"] and not scales["different_scales"] \
                    and not scales["only_in_second"]
                out = onnx_path(size, f"int8-{recipe}+{name}-n{CALIB_IMAGES}")
                v = {"variant": f"int8-{recipe}+{name}", "stripped_tensors": done, "qdq_pairs_removed": len(done), "checks": checks,
                     "output": str(out.relative_to(ROOT))}
                print(json.dumps({"size": tag(size), **v}, indent=1))
                if not ok:
                    raise SystemExit("check failed, nothing written")
                if not args.dry_run:
                    onnx.save(model, str(out))
                    onnx.checker.check_model(str(out))
                    v |= {"output_sha256": sha(out), **{k: x for k, x in summary(model).items() if k != "op_types"}}
                row["variants"].append(v)
            rows.append(row)
    if args.dry_run:
        return
    record = {"date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(),
              "settings": "Q/DQ pairs on the listed head tensors taken away from the D5 n500 models; no calibration, scales unchanged",
              "paths": {"640x640": paths(onnx.load(str(onnx_path("640", "fp32")), load_external_data=False))}, "models": rows}
    (RESULTS_DIR / "D5b_derive.json").write_text(json.dumps(record, indent=1) + "\n")
    print(RESULTS_DIR / "D5b_derive.json")


if __name__ == "__main__":
    main()
