"""F1920c: U2's end-to-end measurement (scripts/u2_run.py, copied unchanged from feature/u2-pipeline) with the engines of
the 1920x1088-adapted weights. u1_run.engines, which U2's check uses for the engine of build 1, is pointed at the F1920c
builds; U2's rows go to results/F1920c_e2e.jsonl and results/F1920c_e2e_check.jsonl.

  python scripts/f1920c_e2e.py measure --config buf3 --engine <F1920c engine> --build N --modes max --round R
  python scripts/f1920c_e2e.py check --precision int8 --configs buf3
"""

import u1_run
import u2_run
from f1920c_run import engines


def main():
    u1_run.engines = lambda precision: engines(precision)
    u2_run.EXPERIMENT = "F1920c_e2e"
    original = u2_run.check

    def check(args):
        original(args)
        # u2_run writes <EXPERIMENT>_check.jsonl, i.e. F1920c_e2e_check.jsonl

    u2_run.check = check
    u2_run.main()


if __name__ == "__main__":
    main()
