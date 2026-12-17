"""Set aside the IProfiler rows of results/D4_profile.jsonl (or --file) that ran in the slow mode.

On this machine the layer profile of one engine comes out in two modes: in some passes every block is about 1.3 to 1.9
times longer than in the others (seen in D2 and in every D4 profile session). The slow rows are marked invalid with this
reason, never deleted: a row whose total is more than --limit times the smallest valid total of the same engine.
Prints the totals of every engine before and after.
"""

import argparse
import json
from collections import defaultdict

from common import RESULTS_DIR

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=float, default=1.2)
    p.add_argument("--file", default="D4_profile.jsonl", help="profile file in results/, e.g. D4b_profile.jsonl")
    args = p.parse_args()
    PATH = RESULTS_DIR / args.file
    rows = [json.loads(x) for x in open(PATH)]
    best = defaultdict(lambda: float("inf"))
    for r in rows:
        if r["status"] == "valid":
            best[r["engine"]] = min(best[r["engine"]], r["total_ms"])
    for r in rows:
        if r["status"] == "valid" and r["total_ms"] > args.limit * best[r["engine"]]:
            r["status"] = "invalid"
            r["invalid_reason"] = (f"slow IProfiler mode: total {r['total_ms']:.3f} ms is more than {args.limit} x the shortest valid "
                                   f"total of this engine ({best[r['engine']]:.3f} ms); every block is longer, not one layer "
                                   "(scripts/d4_profile_check.py)")
    PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
    totals = defaultdict(list)
    for r in rows:
        totals[r["engine"].split("/")[-1][:90]].append(f"{r['total_ms']:.2f}{'' if r['status'] == 'valid' else '*'}")
    for k, v in totals.items():
        print(k, " ".join(v))
    print("* invalid")


if __name__ == "__main__":
    main()
