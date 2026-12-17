"""Find which intermediate tensors must become engine outputs before the D2 engine agrees with ONNX Runtime.

A diagnosis tool, not an accuracy measurement. Exposing a tensor stops TensorRT from fusing across it. Agreement is the
share of ONNX Runtime's detections (score >= 0.5) on --images fixed-seed val2017 images for which the engine has a
detection of the same class with IoU >= 0.5 and a score >= 0.3. Every step is one build in its own process under the
GPU lock. Writes results/D2_bisect_<name>.json.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import onnx
import torch
from PIL import Image
from torchvision.ops import box_iou

from common import COCO_DIR, RESULTS_DIR, ROOT, now
from pipeline import postprocess, preprocess
from selection import pick


def candidates(path, prefix):
    g = onnx.load(path).graph
    init = {t.name for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}

    def depends_on_input(t, seen):
        stack = [t]
        while stack:
            x = stack.pop()
            if x == "images":
                return True
            if x and x not in seen and x not in init and x in prod:
                seen.add(x)
                if prod[x].op_type != "Shape":
                    stack += prod[x].input
        return False

    names = dict.fromkeys(n.input[0] for n in g.node if n.op_type == "QuantizeLinear" and n.input[0] not in init)
    return [t for t in names if t.startswith(prefix) and depends_on_input(t, set())]


def kind(name):
    """Name without the decoder layer number, so the same tensor of all four layers is searched as one item."""
    name = re.sub(r"(layers|dec_bbox_head)\.\d", r"\1.*", name)
    name = re.sub(r"query_pos_head/act(_\d)?/", "query_pos_head/act*/", name)
    return re.sub(r"decoder/decoder/(Mul|Gather|Add)_\d+_output", r"decoder/decoder/\1_*_output", name)


def detections(backend, names):
    out = []
    for n in names:
        with Image.open(COCO_DIR / "val2017" / n) as img:
            r = backend(preprocess(img)[None].contiguous())
        lab, box, sco = postprocess(r["pred_logits"].clone(), r["pred_boxes"].clone(), torch.tensor([[640, 640]], device="cuda"))
        out.append((lab[0].cpu(), box[0].cpu(), sco[0].cpu()))
    return out


def step(args):
    """Child process: build, run and print the agreement."""
    from d2_diag import Ort, Trt

    expose = json.load(open(args.step))
    names = pick("val2017", args.images, 0)
    ref, got = detections(Ort(args.onnx, []), names), detections(Trt(args.onnx, expose), names)
    total = hit = 0
    for (la, ba, sa), (lb, bb, sb) in zip(ref, got):
        keep = sa >= 0.5
        total += int(keep.sum())
        if keep.any():
            ok = (box_iou(ba[keep], bb) >= 0.5) & (la[keep][:, None] == lb[None]) & (sb[None] >= 0.3)
            hit += int(ok.any(1).sum())
    print("AGREEMENT", json.dumps({"reference_detections": total, "found": hit}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("--prefix", default="/model/decoder/")
    p.add_argument("--name")
    p.add_argument("--images", type=int, default=30)
    p.add_argument("--by-kind", action="store_true", help="search tensors of the same kind in all decoder layers together")
    p.add_argument("--step", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.step:
        return step(args)

    log, path = [], RESULTS_DIR / f"D2_bisect_{args.name}.json"

    def agreement(expose, label):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(expose, f)
        r = subprocess.run([str(ROOT / "scripts/gpu_run.sh"), sys.executable, __file__, args.onnx, "--images", str(args.images),
                            "--step", f.name], capture_output=True, text=True, cwd=ROOT)
        os.unlink(f.name)
        line = next((x for x in r.stdout.splitlines() if x.startswith("AGREEMENT")), None)
        if line is None:
            raise SystemExit(r.stdout[-1500:] + r.stderr[-3000:])
        res = json.loads(line.split(" ", 1)[1])
        share = res["found"] / res["reference_detections"]
        log.append({"label": label, "exposed": len(expose), "share": share, **res, "tensors": expose})
        path.write_text(json.dumps({"date": now().isoformat(timespec="seconds"), "onnx": args.onnx, "images": args.images,
                                    "steps": log}, indent=1) + "\n")
        print(f"{label:10s} exposed {len(expose):4d}  agreement {share:.3f}", flush=True)
        return share

    groups = {}
    for t in candidates(args.onnx, args.prefix):
        groups.setdefault(kind(t) if args.by_kind else t, []).append(t)
    pool, search = list(groups), agreement
    agreement = lambda keys, label: search([t for k in keys for t in groups[k]], label)
    none, full = agreement([], "none"), agreement(pool, "all")
    limit = (none + full) / 2
    if full - none < 0.2:
        return print("exposing these tensors does not change the result enough to search")
    while len(pool) > 1:
        a, b = pool[: len(pool) // 2], pool[len(pool) // 2 :]
        if agreement(a, "first half") >= limit:
            pool = a
        elif agreement(b, "second half") >= limit:
            pool = b
        else:
            # drop chunks one after the other as long as the rest still restores the result
            print(f"both halves of {len(pool)} are needed, trying to drop smaller chunks", flush=True)
            size = max(1, len(pool) // 4)
            while size:
                i = 0
                while i < len(pool) and len(pool) > 1:
                    rest = pool[:i] + pool[i + size :]
                    if rest and agreement(rest, f"drop {size}") >= limit:
                        pool = rest
                    else:
                        i += size
                size //= 2
            break
    print("smallest set that restores the result:", pool)
    done = json.loads(path.read_text())
    path.write_text(json.dumps(done | {"smallest_set": pool}, indent=1) + "\n")


if __name__ == "__main__":
    main()
