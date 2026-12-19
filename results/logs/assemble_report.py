import subprocess, sys, json
sys.path.insert(0, "scripts")
import fp8_run

PY = sys.executable
def t(*a):
    return subprocess.run([PY, "scripts/fp8_report.py", *a], capture_output=True, text=True, check=True, env={"PYTHONNOUSERSITE": "1"}).stdout.strip()

def builds_table():
    rows = ["| Yapılandırma | Girdi | Build 1 | Build 2 | Build 3 |", "|---|---:|---|---|---|"]
    for size in (640, 1920):
        for kind, name in (("fp16", "FP16 (AutoCast)"), ("int8", "INT8 D2 final")):
            es = fp8_run.reference_builds(kind, size)
            rows.append(f"| {name} | {size} | " + " | ".join(f"`{e.removeprefix('engines/').removesuffix('.engine')}`" for e in es) + " |")
        for c in ("fp8-full", "fp8-full-coord", "fp8-fp16"):
            es = fp8_run.builds(c, size)
            rows.append(f"| {c} | {size} | " + " | ".join(f"`{e.removeprefix('engines/').removesuffix('.engine')}`" for e in es) + " |")
    for c in ("fp8-bb", "fp8-attn"):
        es = fp8_run.builds(c, 640)
        rows.append(f"| {c} (tanı) | 640 | " + " | ".join(f"`{e.removeprefix('engines/').removesuffix('.engine')}`" for e in es) + " | |")
    return "\n".join(rows)

text = open("results/logs/report_text.md").read()
for key, val in {
    "@MAIN@": t("main"), "@SPEED640@": t("speed", "--size", "640"), "@SPEED1920@": t("speed", "--size", "1920"),
    "@INTERIM@": t("interim"), "@LAYERS@": t("layers"), "@DIAG@": t("diag"), "@GRAPHCHECK@": t("graphcheck"),
    "@IDS@": t("ids"), "@BUILDS@": builds_table(),
}.items():
    text = text.replace(key, val)
open("reports/FP8_2026-12-20.md", "w").write(text)
