"""D4: an INT8 configuration that meets the acceptance criterion at 640x640, batch 1. Wraps the D2 scripts, unchanged.

  derive    a variant of the D2 entropy-500 model without recalibration (d2_derive.py), record results/D4_quantize_<tag>.json
  build     one engine build of a variant (--index 1 to 3) with build_trt.py at the locked clock. --opt-level 5 builds with
            builder optimization level 5 instead of the default 3 (protocol variant, step 3), --fp16 builds the FP16
            reference ONNX (engines/dfine-m_fp16_autocast.onnx) instead of a Q/DQ model
  eval      full val2017 mAP of a build with eval_coco.py (build 1; builds 2 and 3 only for the final configurations)
  ort       full val2017 mAP of the variant's Q/DQ model in ONNX Runtime (d2_diag.py), results/D4_ort.jsonl
  compare   build 1 against ONNX Runtime with the same Q/DQ model or against the D1 FP16 engine, 100 val images
  profile   per-layer times (IProfiler, 200 runs, locked clock) of the given engines, results/D4_profile.jsonl
  reformat  Reformat layers of every profiled engine (d2_reformat.py rules), results/D4_reformat.json
  latency-engine  protocol latency of one engine with latency.py into results/D4.jsonl
  round     latency of the FP16 reference, of the D2 final configuration and of every build of --tags in turn, one session
  quantize1920  one entropy calibration (500 images) of the 1920x1088 FP32 model of D2b with every node (D4 ek 1: the D2b
            model left the backbone out, so it has no backbone scales). --size 1920 variants are derived from it
  check1920 derives the D2 final configuration from that model and compares it with the D2b model (d2_derive.py --check)

--size 1920: the variant is the 1920x1088 one (tag prefix 1920x1088-), and eval and latency replace the shared scripts'
preprocess with the plain 1920x1088 resize of d2b_run.py while they run, as D2b did.
Rows of the shared scripts go to results/D4.jsonl. calib_method is filled by the D2 wrapper, as in D2.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import d2_engine
from common import RESULTS_DIR, ROOT, now

EXPERIMENT = "D4"
BASE = "D2_quantize_entropy-n500.json"
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
D2_STRIP = [r".*self_attn/MatMul_[34]$", r"/model/decoder/decoder/(Add|Clip)(_\d+)?$", r".*cross_attn/(Add|Mul_\d+)$"]
FP16_ONNX = "engines/dfine-m_fp16_autocast.onnx"
FP16_TAG = "autocast"
HI = "1920x1088"
BASE_1920 = f"D4_quantize_{HI}-entropy-n500.json"
FP16_ONNX_1920 = "engines/D2b/dfine-m_1920x1088_fp16.onnx"

# Every backbone node loses its Q/DQ except the ones the lookahead names. In HGNetv2-B2, stages 0 and 1 have plain 3x3
# convolutions (layers.k/conv) and no conv1 + conv2 pairs; they are neither downsample nor aggregation, so they stay FP16.
VARIANTS = {
    "bb-dsagg-encoder-decoder-noattn-nocoord-entropy-n500":
        [r"/model/backbone/(?!stages\.\d/(downsample|blocks/blocks\.\d+/aggregation)/)", *D2_STRIP],
    "bb23-dsagg-encoder-decoder-noattn-nocoord-entropy-n500":
        [r"/model/backbone/(?!stages\.[23]/(downsample|blocks/blocks\.\d+/aggregation)/)", *D2_STRIP],
    # step 2: aggregation convolutions only, every stage, downsample FP16
    "bb-agg-encoder-decoder-noattn-nocoord-entropy-n500":
        [r"/model/backbone/(?!stages\.\d/blocks/blocks\.\d+/aggregation/)", *D2_STRIP],
    # step 2: only aggregation.1, the 1x1 conv with a single input; aggregation.0 reads the concat of the block's layers
    "bb-agg1-encoder-decoder-noattn-nocoord-entropy-n500":
        [r"/model/backbone/(?!stages\.\d/blocks/blocks\.\d+/aggregation/aggregation\.1/)", *D2_STRIP],
}


def rows(name=f"{EXPERIMENT}.jsonl"):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def py(*cmd):
    print(now().strftime("%H:%M:%S"), " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def set_opt_level(level):
    """Builder optimization level for every builder config made in this process (build_trt.py records the value)."""
    import tensorrt as trt

    make = trt.Builder.create_builder_config

    def create(self):
        config = make(self)
        config.builder_optimization_level = level
        return config

    trt.Builder.create_builder_config = create


def engine_args(tag, index=1):
    return argparse.Namespace(method="entropy", images=500, tag=tag, index=index, reference="fp16",
                              clock_mode="locked", dry_run=False)


def sized(args, tag):
    return f"{HI}-{tag}" if args.size == 1920 else tag


def use_1920_preprocess(*modules):
    from d2b_run import preprocess

    for m in modules:
        m.preprocess = preprocess


def build(args):
    d2_engine.EXPERIMENT = EXPERIMENT
    if args.opt_level != 3:
        set_opt_level(args.opt_level)
    if args.fp16:
        import build_trt

        hi = args.size == 1920
        return build_trt.build(argparse.Namespace(
            onnx=FP16_ONNX_1920 if hi else FP16_ONNX, experiment=EXPERIMENT, model="dfine-m", precision="fp16", tf32="on",
            variant=sized(args, FP16_TAG) + (f"-opt{args.opt_level}" if args.opt_level != 3 else ""), builds=3, quant_method=None,
            calib_images=None, profile_iters=0, clock_mode="locked", lock_mhz=d2_engine.LOCK_MHZ,
            note=f"FP16 reference ONNX of {'D2b, input 1920x1088' if hi else 'D1'}, builder optimization level {args.opt_level}."),
            args.index)
    tag = sized(args, args.tag)
    if args.opt_level != 3:  # same Q/DQ model, own quantization record name
        source = next(RESULTS_DIR / f"{e}_quantize_{tag}.json" for e in (EXPERIMENT, "D2_kademeli", "D2b")
                      if (RESULTS_DIR / f"{e}_quantize_{tag}.json").exists())
        tag = f"{tag}-opt{args.opt_level}"
        target = RESULTS_DIR / f"{EXPERIMENT}_quantize_{tag}.json"
        if not target.exists():
            record = json.loads(source.read_text())
            record["note"] = f"copy of {source.name} for the builds with builder optimization level {args.opt_level}"
            target.write_text(json.dumps(record, indent=1) + "\n")
        link = ROOT / f"engines/D2_onnx/dfine-m_int8_{tag}.onnx"
        if not link.exists():
            link.symlink_to(f"dfine-m_int8_{sized(args, args.tag)}.onnx")
        import hashlib

        expected = json.loads(source.read_text())["output_sha256"]
        if hashlib.sha256(link.read_bytes()).hexdigest() != expected:  # D4: a first version linked the 640 model here
            raise SystemExit(f"{link} is not the model of {source.name}")
    d2_engine.build(engine_args(tag, args.index))


def evaluate(args):
    d2_engine.EXPERIMENT = EXPERIMENT
    if args.size == 1920:
        import eval_coco

        use_1920_preprocess(eval_coco)
    d2_engine.evaluate(engine_args(sized(args, args.tag), args.index))


def eval_engine(args):
    """Full val2017 mAP of any engine (FP16 too) with eval_coco.py, the 1920x1088 pre-processing for 1920x1088 engines."""
    import eval_coco

    info = json.loads((ROOT / args.engine).with_suffix(".json").read_text())
    d2_engine.with_calib_method(eval_coco, info.get("calib_method"))
    if HI in Path(args.engine).name:
        use_1920_preprocess(eval_coco)
    sys.argv = ["eval_coco.py", "--backend", "tensorrt", "--engine", args.engine, "--experiment", EXPERIMENT,
                "--precision", info["precision"], "--tf32", "on", "--note", args.note]
    eval_coco.main()


def compare(args):
    d2_engine.EXPERIMENT = EXPERIMENT
    a = engine_args(sized(args, args.tag))
    a.reference = args.reference
    d2_engine.compare(a)


def ort(args):
    if args.size == 1920:  # in this process, with the 1920x1088 pre-processing, as d2b_run.py ort-eval
        import d2_diag
        import eval_coco

        use_1920_preprocess(eval_coco)
        sys.argv = ["d2_diag.py", f"engines/D2_onnx/dfine-m_int8_{sized(args, args.tag)}.onnx", "--backend", "ort",
                    "--label", "onnxruntime 1920x1088", "--out", str(RESULTS_DIR / f"{EXPERIMENT}_ort.jsonl")]
        return d2_diag.main()
    py("scripts/d2_diag.py", f"engines/D2_onnx/dfine-m_int8_{args.tag}.onnx", "--backend", "ort", "--label", "onnxruntime",
       "--out", str(RESULTS_DIR / f"{EXPERIMENT}_ort.jsonl"))


def latency_engine(args):
    import latency as shared

    info = json.loads((ROOT / args.engine).with_suffix(".json").read_text())
    if info.get("clock_mode") not in ("locked", None):
        raise SystemExit("engine was not built at the locked clock")
    d2_engine.with_calib_method(shared, info.get("calib_method"))
    if HI in Path(args.engine).name:
        use_1920_preprocess(shared)
    sys.argv = ["latency.py", "--backend", "tensorrt", "--engine", args.engine, "--experiment", EXPERIMENT,
                "--precision", info["precision"], "--tf32", "on", "--clock-mode", "locked", "--lock-mhz", str(d2_engine.LOCK_MHZ)]
    if args.note:
        sys.argv += ["--note", args.note]
    shared.main()


def builds(tag, source=f"{EXPERIMENT}.jsonl", precision="int8"):
    """Engine paths of builds 1 to 3 of a tag, newest valid locked build of each index."""
    out = {}
    for r in rows(source):
        m = re.search(rf"_{precision}_tf32-on-{re.escape(tag)}-b(\d)_trt-build_", r["run_id"])
        if m and r["status"] == "valid" and r["clock_mode"] == "locked":
            out[int(m.group(1))] = f"engines/{r['run_id']}.engine"
    return [out[i] for i in sorted(out)]


def fp16_engines(opt_level=3):
    if opt_level == 3:
        from d2_kademeli import fp16_engines as d2_fp16

        return d2_fp16()
    return builds(f"{FP16_TAG}-opt{opt_level}", precision="fp16")


def group(name):
    """Builds 1 to 3 of a round member: fp16 (the D1/D1b reference engines), fp16-opt5, d2final (the D2 engines),
    d2final-opt5, the same with -1920 (fp16-1920 and d2final-1920 are the D2b engines), or a D4 tag."""
    fixed = {
        "fp16": lambda: fp16_engines(3),
        "fp16-opt5": lambda: fp16_engines(5),
        "d2final": lambda: builds(D2_FINAL, "D2_kademeli.jsonl"),
        "d2final-opt5": lambda: builds(f"{D2_FINAL}-opt5"),
        "fp16-1920": lambda: builds(f"{HI}-{FP16_TAG}", "D2b.jsonl", "fp16"),
        "fp16-1920-opt5": lambda: builds(f"{HI}-{FP16_TAG}-opt5", precision="fp16"),
        "d2final-1920": lambda: builds(f"{HI}-{D2_FINAL}", "D2b.jsonl"),
        "d2final-1920-opt5": lambda: builds(f"{HI}-{D2_FINAL}-opt5"),
    }
    return fixed[name]() if name in fixed else builds(name)


def round_(args):
    """Latency in turn: build i of every member (default the FP16 reference, the D2 final configuration and --tags), i = 1..3."""
    names = args.members or ["fp16", "d2final", *args.tags]
    groups = [(n, group(n)) for n in names]
    for name, es in groups:
        if len(es) != 3:
            raise SystemExit(f"{name}: {len(es)} builds, 3 needed")
    note = f"D4 round {now().strftime('%Y%m%d-%H%M%S')}, members {names}, engines measured in turn."
    for i in range(3):
        for name, es in groups:
            py("scripts/d4_run.py", "latency-engine", "--engine", es[i], "--note", f"{name}, build {i + 1}. {note}")


def profile(args):
    from d2_kademeli import profile_engines

    profile_engines(args.engines, 200, out=f"{EXPERIMENT}_profile.jsonl")


def reformat(args):
    from d2_kademeli import jsonl
    from d2_reformat import analyze

    newest = {r["engine"]: r for r in jsonl(f"{EXPERIMENT}_profile.jsonl") if r["status"] == "valid"}
    out = [analyze(e, {x["layer"]: x["ms"] for x in r["layers"]}) | {"profile_date": r["date"]} for e, r in newest.items()]
    (RESULTS_DIR / f"{EXPERIMENT}_reformat.json").write_text(json.dumps(out, indent=1) + "\n")
    for e in out:
        q = [x for x in e["reformats"] if x["kind"] != "layout"]
        print(f"{Path(e['engine']).name[:110]}: {len(e['reformats'])} reformat, {len(q)} quantize/dequantize, "
              f"{sum(x['ms'] or 0 for x in e['reformats']):.3f} ms")


def derive(args):
    for tag in args.tags:
        py("scripts/d2_derive.py", "--base", BASE_1920 if args.size == 1920 else BASE, "--strip", *VARIANTS[tag],
           "--tag", sized(args, tag), "--experiment", EXPERIMENT)


def quantize1920(args):
    import hashlib

    import d2_quantize
    from d2b_run import preprocess

    info = json.loads((RESULTS_DIR / "D2b_export.json").read_text())

    def check_source(path):
        sha = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if sha != info["sha256"]:
            raise SystemExit(f"{path} is not the exported 1920x1088 file")
        return sha

    d2_quantize.check_source, d2_quantize.preprocess = check_source, preprocess
    sys.argv = ["d2_quantize.py", "--onnx", info["file"], "--method", "entropy", "--images", "500", "--experiment", EXPERIMENT,
                "--tag", f"{HI}-entropy-n500"]
    d2_quantize.main()


def check1920(args):
    py("scripts/d2_derive.py", "--base", BASE_1920, "--strip", "/model/backbone/", *D2_STRIP,
       "--check", f"D2b_quantize_{HI}-{D2_FINAL}.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["derive", "build", "eval", "ort", "compare", "profile", "reformat", "latency-engine", "round",
                                    "quantize1920", "check1920", "eval-engine"])
    p.add_argument("--size", type=int, choices=[640, 1920], default=640)
    p.add_argument("--tag")
    p.add_argument("--tags", nargs="+", default=[])
    p.add_argument("--members", nargs="+", default=[], help="round only: fp16, fp16-opt5, d2final or D4 tags, in this order")
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--opt-level", type=int, default=3)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--reference", choices=["fp16", "ort"], default="ort")
    p.add_argument("--engine")
    p.add_argument("--engines", nargs="+", default=[])
    p.add_argument("--note", default="")
    args = p.parse_args()
    {"derive": derive, "build": build, "eval": evaluate, "ort": ort, "compare": compare, "profile": profile,
     "reformat": reformat, "latency-engine": latency_engine, "round": round_, "quantize1920": quantize1920,
     "check1920": check1920, "eval-engine": eval_engine}[args.step](args)


if __name__ == "__main__":
    main()
