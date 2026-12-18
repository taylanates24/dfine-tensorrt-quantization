# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""Names, paths and the pre-processing of D5 (YOLO26m, NMS-free head, TensorRT), for both environments.

Sizes: 640x640, the protocol size, and 1088x1920 (height x width), the speed reference of D2b. Sides are multiples of 32.

Pre-processing at any size follows the val steps of Ultralytics 8.4.242 (yolo_pipeline.py does the same at 640x640):
  1. BaseDataset.load_image: the long side to max(height, width) with linear interpolation, also when that enlarges
  2. LetterBox(new_shape=(height, width), scaleup=False): scale down to fit if needed, pad to the size with 114, centered
At 1088x1920 a 640x480 image is therefore first enlarged to 1920x1440, then reduced to 1451x1088 and padded left and right.
D-FINE's 1920x1088 input (D2b) is a plain resize to 1920x1088 without padding. See reports/D5_hazirlik_<date>.md.

OpenCV is needed for the pre-processing and is in .condaenv-yolo only. Nothing here imports Ultralytics.
"""

import math

import numpy as np
import torch

from common import ROOT

SIZES = {"640": (640, 640), "1920": (1088, 1920)}
PAD_VALUE = 114
ONNX_DIR = ROOT / "engines" / "D5"
CALIB_DIR = ROOT / "data" / "calib"
SEED = 0
CALIB_IMAGES = 500  # INT8, train2017, the first 500 of the seed 0 list, as D2
AUTOCAST_IMAGES = 128  # FP16, the first 128 of the same list, as D1
OUTPUT = "output0"  # (1, 300, 6): x1, y1, x2, y2, score, class, in input pixels


def tag(size):
    h, w = SIZES[size]
    return f"{h}x{w}"


def onnx_path(size, kind):
    """kind: fp32, fp16, int8-entropy-n500, int8-ultralytics-n500."""
    return ONNX_DIR / f"yolo26m_{tag(size)}_{kind}.onnx"


def letterbox(im, shape):
    """BGR uint8 HWC -> (RGB uint8 CHW array, meta). meta: gain_h, gain_w, pad_left, pad_top, width, height."""
    import cv2

    h0, w0 = im.shape[:2]
    long_side = max(shape)
    r = long_side / max(h0, w0)
    if r != 1:
        im = cv2.resize(im, (min(math.ceil(w0 * r), long_side), min(math.ceil(h0 * r), long_side)), interpolation=cv2.INTER_LINEAR)
    h1, w1 = im.shape[:2]
    s = min(shape[0] / h1, shape[1] / w1, 1.0)
    w2, h2 = max(round(w1 * s), 1), max(round(h1 * s), 1)
    if (w1, h1) != (w2, h2):
        im = cv2.resize(im, (w2, h2), interpolation=cv2.INTER_LINEAR)
    dw, dh = (shape[1] - w2) / 2, (shape[0] - h2) / 2
    top, bottom, left, right = round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1)
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    meta = np.array([h1 / h0 * s, w1 / w0 * s, left, top, w0, h0], dtype=np.float64)
    return np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1)), meta


def preprocess_for(size):
    """A yolo_pipeline.preprocess for another size, for the shared scripts: im -> (CHW float32 in [0, 1], meta)."""
    shape = SIZES[size]

    def preprocess(im):
        x, meta = letterbox(im, shape)
        return torch.from_numpy(x).float() / 255.0, torch.from_numpy(meta)

    return preprocess


def use_size(size):
    """Make the shared scripts' yolo26m use this size's pre-processing, as d2b_run.py does for D-FINE."""
    import dataclasses

    import pipeline

    base = pipeline.MODELS["yolo26m"]
    pipeline.MODELS["yolo26m"] = lambda: dataclasses.replace(
        base(), preprocess=preprocess_for(size), note=base().note.replace("640x640", tag(size)))


def head_output_pattern(names):
    """Ultralytics' head_output_pattern (utils/export/engine.py of 8.4.242) on a list of node names.

    The bare convolutions of the last /model.N/ block outside its Conv blocks, and DFL. Copied here so the main
    environment, which has no Ultralytics, gets the same pattern; d5_exclusions.py checks it against the original.
    """
    import re

    head = max((int(m[1]) for n in names if (m := re.search(r"/model\.(\d+)/", n))), default=-1)
    return re.compile(rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/)")


def calib_files(size, n=CALIB_IMAGES):
    """Per-image uint8 CHW .npy files of the first n images of the seed 0 list, written by d5_calib.py."""
    d = CALIB_DIR / f"d5_yolo26m_{tag(size)}_seed{SEED}_n{CALIB_IMAGES}"
    files = sorted(d.glob("*.npy"))[:n]
    if len(files) != n:
        raise SystemExit(f"{d} has {len(files)} files, expected {n}: run d5_calib.py")
    return files


class CalibReader:
    """onnxruntime CalibrationDataReader over calib_files(): one float32 (1, 3, H, W) image per call, as D2."""

    def __init__(self, files, input_name="images"):
        self.files, self.input_name, self.i = list(files), input_name, 0

    def load(self, i):
        return {self.input_name: np.load(self.files[i]).astype(np.float32)[None] / 255.0}

    def get_first(self):
        # ModelOpt reads the first input for its graph checks without advancing the reader (as D2's ImageReader)
        return self.load(0)

    def get_next(self):
        if self.i >= len(self.files):
            return None
        self.i += 1
        return self.load(self.i - 1)

    def rewind(self):
        self.i = 0

    def __len__(self):
        return len(self.files)

