# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""YOLO26 pre- and post-processing for the shared scripts, the NMS-free (one-to-one) head only.

The steps are those of Ultralytics 8.4.242 `model.val(rect=False, nms=False)`, see docs/baseline_yolo26.md:
  load         OpenCV decode to BGR, as ultralytics.utils.patches.imread does for JPEG files
  preprocess   long side to 640 with linear interpolation (BaseDataset.load_image), then LetterBox(scaleup=False):
               centered padding to 640x640 with value 114. RGB, CHW, float32 / 255
  postprocess  the head already selected 300 boxes (x1, y1, x2, y2, score, class) in input pixels. Back to image
               pixels with the gains and padding of the letterbox (ops.scale_boxes), clipped to the image.
               The score threshold 0.001 of the validator is ModelSpec.min_score, applied by eval_coco.py.

OpenCV is in .condaenv-yolo only, so YOLO26 runs use that environment. PyTorch inference also needs Ultralytics.
Check against Ultralytics: scripts/yolo_check_prepost.py.
"""

import math
import os

import numpy as np
import torch

INPUT_SIZE = 640
PAD_VALUE = 114
MAX_DET = 300  # DetectionValidator sets the head's max_det to max(args.max_det, 300), and args.max_det is 300
WEIGHTS = "data/weights/yolo26m.pt"
OUTPUTS = ("output0",)  # name of the (N, 300, 6) output in Ultralytics' ONNX export


def require_yolo_env():
    """Stop unless scripts/d5a_env.sh set its variables: Ultralytics writes to the home folder and installs packages without them."""
    wrong = [k for k, v in (("YOLO_OFFLINE", "true"), ("YOLO_AUTOINSTALL", "false"), ("PYTHONNOUSERSITE", "1")) if os.environ.get(k) != v]
    wrong += [k for k in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR") if f"{os.sep}data{os.sep}d5a_yolo{os.sep}" not in os.environ.get(k, "") + os.sep]
    if wrong:
        raise SystemExit(f"not set as scripts/d5a_env.sh sets them: {', '.join(wrong)}. Run `source scripts/d5a_env.sh` first.")


def load(path):
    import cv2

    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return im


def preprocess(im):
    """BGR uint8 HWC -> (CHW float32 in [0, 1], meta). meta: gain_h, gain_w, pad_left, pad_top, width, height."""
    import cv2

    h0, w0 = im.shape[:2]
    r = INPUT_SIZE / max(h0, w0)
    if r != 1:
        im = cv2.resize(im, (min(math.ceil(w0 * r), INPUT_SIZE), min(math.ceil(h0 * r), INPUT_SIZE)), interpolation=cv2.INTER_LINEAR)
    h1, w1 = im.shape[:2]
    s = min(INPUT_SIZE / h1, INPUT_SIZE / w1, 1.0)
    w2, h2 = max(round(w1 * s), 1), max(round(h1 * s), 1)
    if (w1, h1) != (w2, h2):
        im = cv2.resize(im, (w2, h2), interpolation=cv2.INTER_LINEAR)
    dw, dh = (INPUT_SIZE - w2) / 2, (INPUT_SIZE - h2) / 2
    top, bottom, left, right = round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1)
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    x = torch.from_numpy(np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))).float() / 255.0
    meta = torch.tensor([h1 / h0 * s, w1 / w0 * s, left, top, w0, h0], dtype=torch.float64)
    return x, meta


def postprocess(outputs, meta):
    """(N, 300, 6) head output and (N, 6) meta -> labels, xyxy boxes in image pixels, scores, each with 300 per image."""
    y = outputs[0].float()
    boxes = y[..., :4].clone()
    gain_h, gain_w, left, top, w, h = (m[:, None] for m in meta.unbind(-1))
    # float32 like Ultralytics, whose Python float gains become float32 in the tensor operation
    boxes[..., 0::2] = ((boxes[..., 0::2] - left.float()[..., None]) / gain_w.float()[..., None])
    boxes[..., 1::2] = ((boxes[..., 1::2] - top.float()[..., None]) / gain_h.float()[..., None])
    boxes[..., 0::2] = boxes[..., 0::2].clamp(min=0).minimum(w.float()[..., None])
    boxes[..., 1::2] = boxes[..., 1::2].clamp(min=0).minimum(h.float()[..., None])
    return y[..., 5].long(), boxes, y[..., 4]


class TorchBackend:
    """PyTorch FP32 through Ultralytics' AutoBackend, set up as DetectionValidator does for nms=False."""

    name = "torch"

    def __init__(self, weights, device="cuda"):
        require_yolo_env()
        from ultralytics.nn.autobackend import AutoBackend

        self.model = AutoBackend(model=str(weights), device=torch.device(device), fp16=False, fuse=True, verbose=False, end2end=True)
        self.model.model.set_head_attr(max_det=MAX_DET, agnostic_nms=False)
        self.model.eval()
        if not self.model.end2end:
            raise SystemExit("the model did not switch to its one-to-one head")

    @torch.inference_mode()
    def __call__(self, images):
        y = self.model(images)
        return (y[0] if isinstance(y, (list, tuple)) else y,)
