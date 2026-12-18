"""U3 diagnosis: max mode only, with another warmup and frame count, rows in results/U3_diag_e2e.jsonl.

Before the U3 round, a trial of b2-buf2 INT8 build 1 (warmup 50, 300 frames, nothing written) gave 248.3 FPS; the round gave
about 223 FPS for the same engine and configuration (warmup 200, 1000 frames). This runs u3_run.measure unchanged in max
mode only, with the warmup and frame count given, so the two settings can be compared under the same conditions.

  python scripts/u3_diag.py measure --config b2-buf2 --engine ... --warmup 50 --iters 300 --repeats 3 --note ...
"""

import u3_run


def main():
    u3_run.MODES = {1: ("max",), 2: ("max",)}
    u3_run.EXPERIMENT = "U3_diag"
    u3_run.main()


if __name__ == "__main__":
    main()
