"""Diagnosis of the D2 accuracy collapse. Not part of the D2 grid: rows go to results/D2_diag.jsonl only.

Full val2017 mAP of one Q/DQ model in different runtimes:
  --backend ort                 ONNX Runtime, CUDA provider first, graph optimizations off
  --backend trt                 a new TensorRT engine, same builder settings as build_trt.py
  --backend trt --expose a,b    the same with intermediate tensors added as engine outputs. This stops TensorRT from
                                fusing across them, and NaN and inf values in them are counted over all images.
Pre-processing, post-processing and scoring are those of eval_coco.py.
"""

import argparse
import json

import onnx
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import eval_coco
from common import COCO_DIR, RESULTS_DIR, now, repo_commit
from eval_coco import ValSet
from pipeline import COCO_IDS, model_functions, model_spec, postprocess

ENCODER = "/model/encoder/encoder.0/layers.0/"


def expose(path, names):
    m = onnx.load(path)
    half = any(t.data_type == onnx.TensorProto.FLOAT16 for t in m.graph.initializer)
    for n in names:
        m.graph.output.append(onnx.helper.make_tensor_value_info(
            n, onnx.TensorProto.FLOAT16 if half else onnx.TensorProto.FLOAT, None))
    return m.SerializeToString()


class Ort:
    def __init__(self, path, names):
        import onnxruntime as ort

        ort.preload_dlls()
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.log_severity_level = 3
        self.s = ort.InferenceSession(expose(path, names), so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.info = {"providers": self.s.get_providers()}
        self.names = ["pred_logits", "pred_boxes", *names]

    def __call__(self, x):
        return {n: torch.from_numpy(v).cuda() for n, v in zip(self.names, self.s.run(self.names, {"images": x.numpy()}))}


class Trt:
    def __init__(self, path, names):
        import tensorrt as trt

        log = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(log)
        network = builder.create_network()
        parser = trt.OnnxParser(network, log)
        if not parser.parse(expose(path, names)):
            raise SystemExit(str(parser.get_error(0)))
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.TF32)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        self.engine = trt.Runtime(log).deserialize_cuda_engine(bytes(builder.build_serialized_network(network, config)))
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.types = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.names = ["pred_logits", "pred_boxes", *names]
        self.info, self.buf = {}, {}

    def __call__(self, x):
        x = x.cuda().contiguous()
        self.ctx.set_input_shape("images", tuple(x.shape))
        self.ctx.set_tensor_address("images", x.data_ptr())
        for n in self.names:
            if n not in self.buf:
                self.buf[n] = torch.empty(tuple(self.ctx.get_tensor_shape(n)), device="cuda",
                                          dtype=self.types[self.engine.get_tensor_dtype(n)])
            self.ctx.set_tensor_address(n, self.buf[n].data_ptr())
        self.stream.wait_stream(torch.cuda.current_stream())
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        self.stream.synchronize()
        return self.buf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("--backend", choices=["ort", "trt"], required=True)
    p.add_argument("--expose", default="", help="comma-separated tensor names, @ stands for " + ENCODER)
    p.add_argument("--label", required=True)
    p.add_argument("--out", default=str(RESULTS_DIR / "D2_diag.jsonl"))
    args = p.parse_args()
    names = [n.replace("@", ENCODER) for n in args.expose.split(",") if n]

    backend = (Ort if args.backend == "ort" else Trt)(args.onnx, names)
    coco = COCO(str(COCO_DIR / "annotations/instances_val2017.json"))
    # D-FINE's load and pre-processing as eval_coco.py gives them since D5: the decoded RGB image, eval_coco.preprocess
    # (looked up when called, so the 1920x1088 runs that replace it keep working), the original size
    load, prepare, _ = model_functions(model_spec("dfine-m"), eval_coco)
    loader = torch.utils.data.DataLoader(ValSet(coco, load, prepare), batch_size=1, num_workers=8)
    dets, bad = [], {n: {"values": 0, "nan": 0, "inf": 0, "images_with_nan": 0} for n in names}
    with torch.inference_mode():
        for k, (ids, sizes, images) in enumerate(loader):
            out = backend(images)
            for n in names:
                nan = int(out[n].isnan().sum())
                bad[n]["values"] += out[n].numel()
                bad[n]["nan"] += nan
                bad[n]["inf"] += int(out[n].isinf().sum())
                bad[n]["images_with_nan"] += nan > 0
            labels, boxes, scores = postprocess(out["pred_logits"], out["pred_boxes"], sizes.cuda())
            boxes[..., 2:] -= boxes[..., :2]
            dets += [{"image_id": int(ids[0]), "category_id": COCO_IDS[c], "bbox": b, "score": s}
                     for c, b, s in zip(labels[0].tolist(), boxes[0].tolist(), scores[0].tolist())]
            if k % 1000 == 0:
                print(f"{k}/{len(loader)}", flush=True)
    ev = COCOeval(coco, coco.loadRes(dets), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    row = {
        "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "label": args.label,
        "onnx": args.onnx, "backend": args.backend, **backend.info, "exposed": names, "non_finite": bad,
        "images": len(loader), "map50_95": ev.stats[0], "map50": ev.stats[1], "ap_small": ev.stats[3],
        "ap_medium": ev.stats[4], "ap_large": ev.stats[5],
    }
    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
