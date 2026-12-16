"""Pre-processing, post-processing and inference backends shared by every precision.

A backend maps a normalized NCHW float32 CUDA tensor to raw (pred_logits, pred_boxes) CUDA tensors.
Decoding happens here, outside the engine, so precisions differ only in the engine.
"""

import json
import sys
from pathlib import Path

import torch
import torchvision.transforms.v2.functional as F

from common import DFINE_DIR, torch_tf32_settings

INPUT_SIZE = 640
NUM_TOP = 300

# D-FINE class index (0-79) -> COCO category id
COCO_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]


def preprocess(img):
    """PIL image -> CHW float32 in [0, 1]. Same ops as D-FINE's val_dataloader: plain resize, no padding."""
    img = F.resize(img.convert("RGB"), [INPUT_SIZE, INPUT_SIZE])
    return F.pil_to_tensor(img).float() / 255.0


def postprocess(logits, boxes, orig_sizes):
    """Same math as DFINEPostProcessor. orig_sizes is (N, 2) as (w, h). Returns labels, xyxy boxes, scores."""
    logits, boxes = logits.float(), boxes.float()
    cx, cy, w, h = boxes.unbind(-1)
    xyxy = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)
    xyxy = xyxy * orig_sizes.repeat(1, 2).unsqueeze(1)
    n_cls = logits.shape[-1]
    scores, idx = torch.topk(logits.sigmoid().flatten(1), NUM_TOP, dim=-1)
    labels = idx % n_cls
    boxes = xyxy.gather(1, (idx // n_cls).unsqueeze(-1).expand(-1, -1, 4))
    return labels, boxes, scores


def load_dfine(config, checkpoint, deploy=True):
    sys.path.insert(0, str(DFINE_DIR))
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(config), resume=str(checkpoint))
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    cfg.model.load_state_dict(state)
    return (cfg.model.deploy() if deploy else cfg.model).eval()


class TorchBackend:
    """PyTorch FP32. Uses D-FINE's deploy graph, the one its ONNX export uses."""

    name = "torch"

    def __init__(self, config, checkpoint, device="cuda"):
        self.model = load_dfine(config, checkpoint).to(device)

    @torch.inference_mode()
    def __call__(self, images):
        out = self.model(images)
        return out["pred_logits"], out["pred_boxes"]


class OrtBackend:
    """ONNX Runtime on the CPU, for output checks only."""

    name = "onnxruntime"

    def __init__(self, onnx_path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def __call__(self, images):
        out = self.session.run(["pred_logits", "pred_boxes"], {"images": images.cpu().numpy()})
        return tuple(torch.from_numpy(o) for o in out)


class TrtBackend:
    """TensorRT engine with one image input and outputs pred_logits, pred_boxes."""

    name = "tensorrt"

    def __init__(self, engine_path):
        import tensorrt as trt

        self.trt = trt
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        mode = self.engine.get_tensor_mode
        self.inputs = [n for n in names if mode(n) == trt.TensorIOMode.INPUT]
        if len(self.inputs) != 1 or not {"pred_logits", "pred_boxes"} <= set(names):
            raise ValueError(f"unexpected engine I/O: {names}")
        self.dtypes = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
        }
        self.outputs = {}

    def __call__(self, images):
        name = self.inputs[0]
        x = images.to(self.dtypes[self.engine.get_tensor_dtype(name)]).contiguous()
        self.context.set_input_shape(name, tuple(x.shape))
        self.context.set_tensor_address(name, x.data_ptr())
        for out in ("pred_logits", "pred_boxes"):
            shape = tuple(self.context.get_tensor_shape(out))
            buf = self.outputs.get(out)
            if buf is None or tuple(buf.shape) != shape:
                dtype = self.dtypes[self.engine.get_tensor_dtype(out)]
                self.outputs[out] = buf = torch.empty(shape, dtype=dtype, device="cuda")
            self.context.set_tensor_address(out, buf.data_ptr())
        self.stream.wait_stream(torch.cuda.current_stream())
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        torch.cuda.current_stream().wait_stream(self.stream)
        return self.outputs["pred_logits"], self.outputs["pred_boxes"]


def add_backend_args(parser):
    parser.add_argument("--backend", choices=["torch", "tensorrt"], default="torch")
    parser.add_argument("--config", default=str(DFINE_DIR / "configs/dfine/dfine_hgnetv2_m_coco.yml"))
    parser.add_argument("--checkpoint", default="data/weights/dfine_m_coco.pth")
    parser.add_argument("--engine", help="engine file, for --backend tensorrt")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--model", default="dfine-m")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--tf32", choices=["on", "off"], help="TF32 flag the engine was built with")
    parser.add_argument("--note", default="")


def backend_note(args):
    if args.backend == "torch":
        return f"{torch_tf32_settings()}. "
    return f"engine {engine_info(args)['build_run_id']}. "


def engine_info(args):
    """Build facts from the engine's sidecar file, written by build_trt.py."""
    return json.loads(Path(args.engine).with_suffix(".json").read_text()) if args.backend == "tensorrt" else {}


def engine_fields(args):
    """Row fields that come from the engine build. Stops if the command line disagrees with the engine."""
    info = engine_info(args)
    if not info:
        return {}
    for k in ("precision", "tf32"):
        if getattr(args, k) != info[k]:
            raise SystemExit(f"--{k} {getattr(args, k)} does not match the engine ({info[k]})")
    keep = ("quant_method", "calib_images", "engine_size_mb", "build_time_s", "layer_precision_summary", "onnx_opset")
    return {k: info[k] for k in keep}


def run_kind(args, what):
    """Run_id part, e.g. torch-latency or tf32-off_trt-latency."""
    return f"{engine_info(args)['tag']}_trt-{what}" if args.backend == "tensorrt" else f"{args.backend}-{what}"


def make_backend(args):
    if args.backend == "torch" and args.tf32:
        raise SystemExit("--tf32 is for TensorRT engines, PyTorch settings are recorded in the note")
    if args.backend == "tensorrt" and not args.tf32:
        raise SystemExit("--tf32 on|off is required for TensorRT engines")
    if args.backend == "tensorrt":
        return TrtBackend(args.engine)
    return TorchBackend(args.config, args.checkpoint)
