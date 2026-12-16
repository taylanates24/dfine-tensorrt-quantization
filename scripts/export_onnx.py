"""Export D-FINE-M to ONNX: fixed 1x3x640x640 input, raw pred_logits and pred_boxes outputs, no post-processing.

Uses the TorchScript exporter, the one D-FINE's own export script was written for, on D-FINE's deploy graph.
Opset 17 and later have LayerNormalization, so the exported graph already holds the op that AutoCast would
otherwise create by fusing. Opset 19 is the first with FP16 scales in Q/DQ, so D2 can start from the same file.
"""

import argparse
import hashlib
import json
from collections import Counter

import onnx
import torch

from common import DFINE_DIR, RESULTS_DIR, ROOT, base_row, now
from pipeline import load_dfine


class RawOutputs(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        out = self.model(images)
        return out["pred_logits"], out["pred_boxes"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(DFINE_DIR / "configs/dfine/dfine_hgnetv2_m_coco.yml"))
    p.add_argument("--checkpoint", default="data/weights/dfine_m_coco.pth")
    p.add_argument("--opset", type=int, default=19)
    p.add_argument("--out", default="engines/dfine-m_fp32.onnx")
    p.add_argument("--experiment", required=True)
    args = p.parse_args()

    model = RawOutputs(load_dfine(args.config, args.checkpoint)).eval()
    settings = {
        "opset_version": args.opset, "dynamo": False, "do_constant_folding": True,
        "input_names": ["images"], "output_names": ["pred_logits", "pred_boxes"],
    }
    with torch.inference_mode():
        torch.onnx.export(model, (torch.rand(1, 3, 640, 640),), args.out, **settings)

    m = onnx.load(args.out)
    onnx.checker.check_model(m, full_check=True)
    io = lambda ts: {t.name: [d.dim_value or d.dim_param for d in t.type.tensor_type.shape.dim] for t in ts}
    env = base_row()
    info = {
        "date": now().isoformat(timespec="seconds"),
        "file": args.out,
        "sha256": hashlib.sha256((ROOT / args.out).read_bytes()).hexdigest(),
        "exporter": "torch.onnx.export (TorchScript)",
        "settings": settings,
        "simplified": False,
        "opset": {o.domain or "ai.onnx": o.version for o in m.opset_import},
        "ir_version": m.ir_version,
        "inputs": io(m.graph.input),
        "outputs": io(m.graph.output),
        "nodes": len(m.graph.node),
        "op_types": dict(Counter(n.op_type for n in m.graph.node).most_common()),
        **{k: env[k] for k in ("torch", "python", "repo_commit", "dfine_commit")},
        "onnx": onnx.__version__,
    }
    (RESULTS_DIR / f"onnx_export_{args.experiment}.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
