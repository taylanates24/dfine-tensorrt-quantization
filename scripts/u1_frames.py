"""U1 frame set: the first 200 images of the val2017 seed 0 list, as decoded 1920x1080 RGB uint8 frames.

The frames stand for decoded video frames in RAM. Upscaling the 640-pixel COCO images to 1920x1080 happens here, once,
and is not part of any measurement. Each image is converted to RGB and resized with PIL bilinear to 1920x1080, ignoring
its aspect ratio. The stack (200, 1080, 1920, 3) is written to data/u1_frames/ (outside git), the record with the file
names, the method and the sha256 to results/U1_frames.json.
"""

import hashlib
import json

import numpy as np
from PIL import Image

from common import COCO_DIR, RESULTS_DIR, ROOT, now, repo_commit
from selection import pick

N, SEED, WIDTH, HEIGHT = 200, 0, 1920, 1080
OUT = ROOT / "data" / "u1_frames" / f"val2017_seed{SEED}_n{N}_{WIDTH}x{HEIGHT}.npy"
RECORD = RESULTS_DIR / "U1_frames.json"


def main():
    names = pick("val2017", N, SEED)
    frames = np.empty((N, HEIGHT, WIDTH, 3), dtype=np.uint8)
    sizes = []
    for i, name in enumerate(names):
        with Image.open(COCO_DIR / "val2017" / name) as img:
            sizes.append(img.size)
            frames[i] = np.asarray(img.convert("RGB").resize((WIDTH, HEIGHT), Image.BILINEAR))
    np.save(OUT, frames)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    RECORD.write_text(json.dumps({
        "date": now().isoformat(timespec="seconds"), "repo_commit": repo_commit(), "file": str(OUT.relative_to(ROOT)),
        "sha256": sha, "shape": list(frames.shape), "dtype": "uint8", "layout": "frame, height, width, RGB",
        "source": f"val2017, selection.pick('val2017', {N}, {SEED}): sorted names, random.Random({SEED}).shuffle, first {N}",
        "method": f"PIL convert('RGB'), resize(({WIDTH}, {HEIGHT}), Image.BILINEAR), aspect ratio not kept",
        "files": names, "original_sizes": sizes,
    }, indent=1) + "\n")
    print(OUT, frames.shape, sha)


if __name__ == "__main__":
    main()
