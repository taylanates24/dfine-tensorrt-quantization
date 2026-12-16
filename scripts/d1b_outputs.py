"""Save the raw outputs of TensorRT engines on a folder of images, on either system. Compared by d1b_compare.py.

  python scripts/d1b_outputs.py <image folder> <output folder> <engine> [<engine> ...]

The input tensors are hashed, so the comparison can show that both systems fed the engine the same numbers.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pipeline import TrtBackend, preprocess


def main():
    images, out, engines = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    names, xs, hashes = [], [], []
    for f in sorted(images.glob("*.jpg")):
        with Image.open(f) as img:
            x = preprocess(img)[None]
        names.append(f.name)
        xs.append(x)
        hashes.append(hashlib.sha256(x.numpy().tobytes()).hexdigest())
    for e in engines:
        backend = TrtBackend(e)
        logits, boxes = [], []
        with torch.inference_mode():
            for x in xs:
                a, b = backend(x.cuda())
                logits.append(a[0].float().cpu().numpy())
                boxes.append(b[0].float().cpu().numpy())
        np.savez(out / f"{Path(e).stem}.npz", images=names, input_sha256=hashes, logits=np.stack(logits), boxes=np.stack(boxes))
        print(e, len(names), flush=True)


if __name__ == "__main__":
    main()
