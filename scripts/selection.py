"""Fixed-seed image selection. The first n names of one shuffled list, so a smaller set is always part of a larger one.

D2 uses the same function for its calibration sets.
"""

import argparse
import json
import random

from common import COCO_DIR, RESULTS_DIR, now


def pick(split, n, seed=0):
    names = sorted(p.name for p in (COCO_DIR / split).glob("*.jpg"))
    random.Random(seed).shuffle(names)
    if n > len(names):
        raise ValueError(f"{split} has only {len(names)} images")
    return names[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train2017", "val2017"], default="train2017")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    path = RESULTS_DIR / "image_lists" / f"{args.split}_seed{args.seed}_n{args.n}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "split": args.split, "seed": args.seed, "n": args.n, "date": now().isoformat(timespec="seconds"),
        "method": "sorted file names, random.Random(seed).shuffle, first n",
        "files": pick(args.split, args.n, args.seed),
    }, indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
