"""D2yan: D-FINE-M INT8 in TensorRT 10.16 (explicit Q/DQ with and without INT8 attention, implicit INT8), next to 11.5.

Steps run in one of two environments. TensorRT 10 engines (variant prefix trt10-) are built and run with the side
environment ./.condaenv-trt10, everything else with the main environment ./.condaenv. `round` picks the interpreter per
engine. The shared scripts are used unchanged; this wrapper only adapts them where TensorRT 10 differs:

  derive    main env. The attention variant (encoder and decoder INT8, coordinate computation FP16, attention MatMuls
            INT8) from the D2 entropy-500 model and from the full 1920x1088 calibration of D4, with d2_derive.py and
            the patterns of D2 final minus the attention one. --check of the 640 result against D2 final
  build     trt10 env. One build (--index 1 to 3) with build_trt.build at the locked clock, rows in results/D2yan.jsonl.
            build_trt.py calls create_network() without flags: in TensorRT 11 every network is strongly typed, in
            TensorRT 10 it is not. For the Q/DQ and AutoCast models the wrapper adds the STRONGLY_TYPED flag, so the
            precision comes from the ONNX model as in 11.5. --config implicit builds the FP32 ONNX model with
            BuilderFlag FP16 and INT8 and an IInt8EntropyCalibrator2 on the 500 calibration images of D2 (same list, same
            pre-processing); build 1 calibrates and writes the cache, builds 2 and 3 read it
  eval      trt10 env. Full val2017 mAP of build 1 with eval_coco.py (d4_run.eval_engine)
  ort       main env. Full val2017 mAP of the attention variant's Q/DQ model in ONNX Runtime (d2_diag.py),
            results/D2yan_ort.jsonl
  compare   trt10 env. Build 1 against ONNX Runtime with the same Q/DQ model, 100 val images (compare_outputs.py),
            results/D2yan_compare/
  trt11-attn  main env. The attention variant in TensorRT 11.5 for comparison, build 1 only (--what build, eval or
            compare against ONNX Runtime), with d2_engine.py as in D2. No latency: the engine is expected to be wrong
  layers    any env. Precision summary of every D2yan build recomputed from its layer dump, results/D2yan_layer_precision.json
            (layer_precision.py reads the TensorRT 11 field "Datatype"; TensorRT 10 writes "Format/Datatype")
  mha       any env. Layers of the D2yan builds and of the 11.5 engines of the round whose name or kernel contains "mha",
            results/D2yan_mha.json
  latency-engine  protocol latency of one engine with latency.py (d4_run.latency_engine), results/D2yan.jsonl
  graph     model-only latency without and with a CUDA Graph (d4b_run.graph), results/D2yan_graph.jsonl
  check     plain and graph outputs on the same inputs (d4b_run.check), results/D2yan_graph_check.jsonl
  round     main env, under one GPU lock held by the caller. For build 1, 2, 3 in turn and every member at 640 and
            1920: latency-engine, then graph, each in a new process of the engine's environment

common.pkg_version("tensorrt") is None in the side environment, whose package is tensorrt_cu12. The wrapper falls back to
tensorrt.__version__, so the rows record the version that ran.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import common
from common import RESULTS_DIR, ROOT, now

EXPERIMENT = "D2yan"
HI = "1920x1088"
PY_MAIN = ROOT / ".condaenv" / "bin" / "python"
PY_TRT10 = ROOT / ".condaenv-trt10" / "bin" / "python"
CALIB_LIST = "results/D2_image_lists/train2017_seed0_n500.json"
CALIB_CACHE = RESULTS_DIR / "D2yan_implicit_entropy2-n500.cache"
ATTN = "encoder-decoder-nocoord-entropy-n500"
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
# D2 final strips the backbone, the self-attention MatMuls and the coordinate nodes. The attention variant keeps the MatMuls.
ATTN_STRIP = ["/model/backbone/", r"/model/decoder/decoder/(Add|Clip)(_\d+)?$", r".*cross_attn/(Add|Mul_\d+)$"]

# config -> size -> (ONNX model, quantization record that holds its sha256 or None)
MODELS = {
    "fp16": {640: ("engines/dfine-m_fp16_autocast.onnx", None), 1920: ("engines/D2b/dfine-m_1920x1088_fp16.onnx", None)},
    "d2final": {640: (f"engines/D2_onnx/dfine-m_int8_{D2_FINAL}.onnx", f"D2_kademeli_quantize_{D2_FINAL}.json"),
                1920: (f"engines/D2_onnx/dfine-m_int8_{HI}-{D2_FINAL}.onnx", f"D2b_quantize_{HI}-{D2_FINAL}.json")},
    "attn": {640: (f"engines/D2_onnx/dfine-m_int8_{ATTN}.onnx", f"D2yan_quantize_{ATTN}.json"),
             1920: (f"engines/D2_onnx/dfine-m_int8_{HI}-{ATTN}.onnx", f"D2yan_quantize_{HI}-{ATTN}.json")},
    "implicit": {640: ("engines/dfine-m_fp32.onnx", None)},
}
VARIANT = {"fp16": "autocast", "d2final": D2_FINAL, "attn": ATTN, "implicit": "implicit-entropy2-n500"}


def _pkg_version(name, _original=common.pkg_version):
    version = _original(name)
    if version is None and name == "tensorrt":
        try:
            import tensorrt

            return tensorrt.__version__
        except ImportError:
            return None
    return version


common.pkg_version = _pkg_version


def variant(config, size):
    return "trt10-" + (f"{HI}-" if size == 1920 else "") + VARIANT[config]


def precision(config):
    return "fp16" if config == "fp16" else "int8"


def rows(name=f"{EXPERIMENT}.jsonl"):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def trt10_builds(config, size):
    import d4_run

    return d4_run.builds(variant(config, size), f"{EXPERIMENT}.jsonl", precision(config))


def py(python, *cmd):
    print(now().strftime("%H:%M:%S"), Path(python).parent.parent.name, " ".join(cmd), flush=True)
    subprocess.run([str(python), *cmd], cwd=ROOT, check=True, env=os.environ | {"PYTHONNOUSERSITE": "1"})


def need_trt10():
    import tensorrt as trt

    if not trt.__version__.startswith("10."):
        raise SystemExit(f"this step needs TensorRT 10 (.condaenv-trt10), found {trt.__version__}")
    return trt


def derive(args):
    import d4_run

    py(PY_MAIN, "scripts/d2_derive.py", "--base", d4_run.BASE, "--strip", *ATTN_STRIP, "--tag", ATTN, "--experiment", EXPERIMENT)
    py(PY_MAIN, "scripts/d2_derive.py", "--base", d4_run.BASE_1920, "--strip", *ATTN_STRIP, "--tag", f"{HI}-{ATTN}",
       "--experiment", EXPERIMENT)
    py(PY_MAIN, "scripts/d2_derive.py", "--base", d4_run.BASE, "--strip", *ATTN_STRIP, "--check", f"D2_kademeli_quantize_{D2_FINAL}.json")


class EntropyCalibrator:
    """IInt8EntropyCalibrator2 over the D2 calibration images, batch 1, pre-processed by pipeline.preprocess."""

    def __new__(cls, trt):
        import torch
        from PIL import Image

        from pipeline import preprocess

        class Calibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self):
                super().__init__()
                self.names = json.loads((ROOT / CALIB_LIST).read_text())["files"]
                self.i, self.used_cache, self.wrote_cache = 0, False, False
                self.buf = torch.empty((1, 3, 640, 640), dtype=torch.float32, device="cuda")

            def get_batch_size(self):
                return 1

            def get_batch(self, names):
                if self.i >= len(self.names):
                    return None
                with Image.open(common.COCO_DIR / "train2017" / self.names[self.i]) as img:
                    self.buf.copy_(preprocess(img)[None])
                torch.cuda.synchronize()
                self.i += 1
                if self.i % 100 == 0:
                    print(f"calibration image {self.i}/{len(self.names)}", flush=True)
                return [int(self.buf.data_ptr())]

            def read_calibration_cache(self):
                if CALIB_CACHE.exists():
                    self.used_cache = True
                    return CALIB_CACHE.read_bytes()
                return None

            def write_calibration_cache(self, cache):
                CALIB_CACHE.write_bytes(bytes(cache))
                self.wrote_cache = True

        return Calibrator()


def build(args):
    import build_trt

    trt = need_trt10()
    onnx_path, record = MODELS[args.config][args.size]
    data = (ROOT / onnx_path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if record:
        expected = json.loads((RESULTS_DIR / record).read_text())["output_sha256"]
        if sha != expected:
            raise SystemExit(f"{onnx_path} is not the model of {record}")
    implicit = args.config == "implicit"
    if implicit and args.index == 3 and not trt10_builds("implicit", 640):
        # the task allows two attempts: builds 1 and 2 both failed, so build 3 is not tried
        raise SystemExit("implicit INT8: builds 1 and 2 failed, build 3 skipped (two attempts, see the D2yan report)")
    make_network, make_config = trt.Builder.create_network, trt.Builder.create_builder_config
    strongly = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)

    def create_network(self, flags=0):
        return make_network(self, flags if implicit else flags | strongly)

    calibrator = EntropyCalibrator(trt) if implicit else None

    def create_config(self):
        config = make_config(self)
        if implicit:
            config.set_flag(trt.BuilderFlag.FP16)
            config.set_flag(trt.BuilderFlag.INT8)
            config.int8_calibrator = calibrator
        return config

    trt.Builder.create_network, trt.Builder.create_builder_config = create_network, create_config
    if implicit:
        cache = (f"calibration cache {CALIB_CACHE.relative_to(ROOT)} sha256 {hashlib.sha256(CALIB_CACHE.read_bytes()).hexdigest()} read, "
                 "no calibration in this build" if CALIB_CACHE.exists() else
                 f"calibration in this build (in build_time_s), cache written to {CALIB_CACHE.relative_to(ROOT)}")
        how = (f"TensorRT 10 implicit quantization: weakly typed network from the FP32 ONNX model, BuilderFlag FP16, INT8 and "
               f"TF32, IInt8EntropyCalibrator2, batch 1, the {CALIB_LIST} images with pipeline.preprocess, {cache}. "
               f"TensorRT chooses every layer's precision.")
    else:
        how = (f"TensorRT 10: create_network with the STRONGLY_TYPED flag, so precision comes from the ONNX model as in "
               f"TensorRT 11.{f' Quantization record results/{record}.' if record else ''}")
    hi = args.size == 1920
    build_trt.build(argparse.Namespace(
        onnx=onnx_path, experiment=EXPERIMENT, model="dfine-m", precision=precision(args.config), tf32="on",
        variant=variant(args.config, args.size), builds=3,
        quant_method=None if args.config == "fp16" else ("trt-implicit" if implicit else "modelopt-onnx-ptq"),
        calib_method=None if args.config == "fp16" else "entropy", calib_images=None if args.config == "fp16" else 500,
        profile_iters=0, clock_mode="locked", lock_mhz=build_trt.LOCK_MHZ,
        note=f"{how} Input {'1920x1088' if hi else '640x640'}, builder optimization level 3 (default).",
    ), args.index)
    if implicit and calibrator.wrote_cache:
        print("calibration cache written:", CALIB_CACHE, CALIB_CACHE.stat().st_size, "bytes")


def evaluate(args):
    import d4_run

    need_trt10()
    d4_run.EXPERIMENT = EXPERIMENT
    args.engine = trt10_builds(args.config, 640)[0]
    d4_run.eval_engine(args)


def ort(args):
    """d2_diag.py in this process. D5 gave eval_coco.ValSet the arguments load and prepare, and d2_diag.py still calls it
    with the COCO object only, so ValSet is given D-FINE's load and pre-processing here (model_functions of pipeline.py:
    the decoded RGB image, pipeline.preprocess, the original size), the steps d2_diag.py used before D5."""
    import d2_diag
    import eval_coco
    import pipeline

    load, prepare, _ = pipeline.model_functions(pipeline.model_spec("dfine-m"), eval_coco)
    d2_diag.ValSet = lambda coco: eval_coco.ValSet(coco, load, prepare)
    sys.argv = ["d2_diag.py", MODELS[args.config][640][0], "--backend", "ort", "--label", "onnxruntime",
                "--out", str(RESULTS_DIR / f"{EXPERIMENT}_ort.jsonl")]
    d2_diag.main()


def compare(args):
    import compare_outputs

    need_trt10()
    if args.size == 1920:
        from d2b_run import preprocess

        compare_outputs.preprocess = preprocess
    compare_outputs.RESULTS_DIR = RESULTS_DIR / f"{EXPERIMENT}_compare"
    compare_outputs.RESULTS_DIR.mkdir(exist_ok=True)
    engine = trt10_builds(args.config, args.size)[0]
    sys.argv = ["compare_outputs.py", "--a", f"ort:{MODELS[args.config][args.size][0]}", "--b", f"trt:{engine}",
                "--name", f"{EXPERIMENT}_{variant(args.config, args.size)}_vs_onnxruntime", "--images", "100", "--seed", "0"]
    compare_outputs.main()


def trt11_attn(args):
    import d2_engine
    import d4_run

    d2_engine.EXPERIMENT = EXPERIMENT
    a = d4_run.engine_args(ATTN, 1)
    if args.what == "build":
        d2_engine.build(a)
    elif args.what == "eval":
        d2_engine.evaluate(a)
    else:
        a.reference = "ort"
        d2_engine.compare(a)


TYPE_WORDS = {"half": "Half", "fp16": "Half", "float": "Float", "fp32": "Float", "int8": "Int8", "int32": "Int32",
              "int64": "Int64", "bool": "Bool", "uint8": "UInt8", "bfloat16": "BFloat16", "bf16": "BFloat16"}


def tensor_type(t):
    """Tensor type of a layer dump entry. TensorRT 11 writes "Datatype", TensorRT 10 "Format/Datatype", which can also
    name the format, e.g. "Channel major FP16 format where channel % 8 == 0"."""
    if t.get("Datatype"):
        return t["Datatype"]
    value = t.get("Format/Datatype") or ""
    for word in re.findall(r"[A-Za-z0-9]+", value):
        if word.lower() in TYPE_WORDS:
            return TYPE_WORDS[word.lower()]
    return f"unknown({value})" if value else "unknown"


def layers(args):
    """Precision summary of every D2yan build from its layer dump, with tensor_type above (the build rows were written
    by layer_precision.py, which reads only "Datatype" and so counted every TensorRT 10 layer as unknown)."""
    import layer_precision

    layer_precision.tensor_type = tensor_type
    out = []
    for r in rows():
        if "_trt-build_" in r["run_id"] and r["status"] == "valid":
            info = json.loads((common.LAYERS_DIR / f"{r['run_id']}.json").read_text())
            values = sorted({t.get("Format/Datatype") or t.get("Datatype") or "" for layer in info["Layers"]
                             for t in layer.get("Inputs", []) + layer.get("Outputs", [])})
            out.append({"build_run_id": r["run_id"], "tensorrt": r["tensorrt"], "row_summary": r["layer_precision_summary"],
                        "summary": layer_precision.summarize(info["Layers"]),
                        "type_values": values})
            print(r["run_id"], out[-1]["summary"])
    (RESULTS_DIR / f"{EXPERIMENT}_layer_precision.json").write_text(json.dumps(out, indent=1) + "\n")


def mha(args):
    """Layers with mha in the name or kernel, with their input and output types, for every valid D2yan build."""
    out = []
    # the 11.5 engines of the round, for comparison
    theirs = {Path(e).stem for name, _, es, _ in members() if name.startswith("trt11") for e in es}
    reference = [r for src in ("D1.jsonl", "D1b.jsonl", "D2_kademeli.jsonl", "D2b.jsonl") for r in rows(src) if r["run_id"] in theirs]
    for r in rows() + reference:
        if "_trt-build_" not in r["run_id"] or r["status"] != "valid":
            continue
        info = json.loads((common.LAYERS_DIR / f"{r['run_id']}.json").read_text())
        hits = [{"name": layer["Name"], "kernel": layer.get("TacticName"), "type": layer.get("LayerType"),
                 "inputs": [tensor_type(t) for t in layer.get("Inputs", [])],
                 "outputs": [tensor_type(t) for t in layer.get("Outputs", [])]}
                for layer in info["Layers"]
                if "mha" in (layer.get("TacticName") or "").lower() or "mha" in layer["Name"].lower()]
        out.append({"build_run_id": r["run_id"], "tensorrt": r["tensorrt"], "layers": len(info["Layers"]),
                    "layer_precision_summary": r["layer_precision_summary"], "mha_layers": hits})
        print(r["run_id"], len(hits), "mha layers", sorted({h["kernel"] for h in hits}))
    (RESULTS_DIR / f"{EXPERIMENT}_mha.json").write_text(json.dumps(out, indent=1) + "\n")


def latency_engine(args):
    import d4_run

    d4_run.EXPERIMENT = EXPERIMENT
    d4_run.latency_engine(args)


def graph(args):
    import d4b_run

    d4b_run.EXPERIMENT = EXPERIMENT
    d4b_run.graph(args)


def check(args):
    import d4b_run

    d4b_run.EXPERIMENT = EXPERIMENT
    d4b_run.check(args)


def members():
    """(name, size, engines of builds 1 to 3, interpreter) of the round, 640 first, then 1920."""
    import d4_run

    out = []
    for size in (640, 1920):
        hi = "-1920" if size == 1920 else ""
        out += [(f"trt11-fp16-{size}", size, d4_run.group("fp16" + hi), PY_MAIN),
                (f"trt11-d2final-{size}", size, d4_run.group("d2final" + hi), PY_MAIN)]
        for config in ("fp16", "d2final", "attn", "implicit"):
            if config == "implicit" and not trt10_builds(config, size):
                print("implicit INT8 has no build (both build attempts failed), not in the round")
                continue
            if size in MODELS[config]:
                out.append((f"trt10-{config}-{size}", size, trt10_builds(config, size), PY_TRT10))
    return out


def round_(args):
    plan = members()
    for name, _, es, _ in plan:
        if len(es) != 3:
            raise SystemExit(f"{name}: {len(es)} builds, 3 needed")
    rid = now().strftime("%Y%m%d-%H%M%S")
    note = f"D2yan round {rid}, TensorRT 10.16 and 11.5 engines in turn, latency.py and the graph measurement."
    for i in range(3):
        for name, _, es, python in plan:
            py(python, "scripts/d2yan_run.py", "latency-engine", "--engine", es[i], "--note", f"{name}, build {i + 1}. {note}")
            py(python, "scripts/d2yan_run.py", "graph", "--engine", es[i], "--config", name, "--build", str(i + 1), "--round", rid,
               "--capture-mode", args.capture_mode)


def main():
    steps = {"derive": derive, "build": build, "eval": evaluate, "ort": ort, "compare": compare, "trt11-attn": trt11_attn, "layers": layers, "mha": mha,
             "latency-engine": latency_engine, "graph": graph, "check": check, "round": round_}
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=steps)
    p.add_argument("--config", default="")
    p.add_argument("--size", type=int, choices=[640, 1920], default=640)
    p.add_argument("--index", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--engine")
    p.add_argument("--what", choices=["build", "eval", "compare"], default="build")
    p.add_argument("--build", type=int, default=0)
    p.add_argument("--round", default="")
    p.add_argument("--note", default="")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--capture-mode", choices=["global", "thread_local", "relaxed"], default="global")
    args = p.parse_args()
    if args.step in ("build", "eval", "ort", "compare") and args.config not in MODELS:
        p.error(f"--config is one of {sorted(MODELS)}")
    if args.step == "build" and args.size not in MODELS[args.config]:
        p.error(f"{args.config} has no {args.size} model")
    steps[args.step](args)


if __name__ == "__main__":
    main()
