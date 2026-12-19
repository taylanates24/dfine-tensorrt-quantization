# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""D5 plan: the GPU runs in order and an estimate of their time from D-FINE's recorded durations. Prints Markdown.

  python scripts/d5_plan.py --results <folder with D1, D2, D2b and D5_shared results>

The durations are D-FINE-M's (a model of similar size), not YOLO26m's, so every time here is an estimate:
  build     mean build_time_s of the build rows, D1/D2 at 640x640 and D2b at 1088x1920, per precision
  quantize  total_s of D2's entropy n500 record (640) and D2b's (1088x1920), ONNX Runtime with the CUDA provider
  autocast  seconds of results/autocast_D1.json (CPU)
  eval      time between the two TensorRT eval rows of results/D5_shared.jsonl (one full val2017 run with model loading)
  latency   median time between consecutive latency runs of one session: D5ab2 (640) and D2b (1088x1920)

Two lines are YOLO26m's own:
  autocast  seconds of results/D5_fp16.json (measured, already done)
  ultralytics quantize  the timing trials of each size (results/D5_quantize_ultralytics_<HxW>_n<N>.json, N < 500):
            a least-squares line through them gives seconds per image and fixed seconds, 500 images follow from it.
            Peak memory is the largest peak_rss_gib of the trials: ModelOpt 0.49.0 builds the histograms image by image
            (ort_calibration._collect_data_histogram_calibrator), so it does not grow with the number of images.
The Ultralytics recipe's CPU calibration and the runs of its engine come last, overnight, with FP16's latency measured again
in that session (Taylan's decisions of 2026-12-17).
Each INT8 recipe also gets its 1088x1920 configuration at 640x640 (d5_derive.py, attention MatMuls without Q/DQ, no new
calibration): build 1 and its 640x640 mAP in TensorRT and in ONNX Runtime, no latency (Taylan's decision of 2026-12-17).
  ort       ONNX Runtime CPU eval of 5000 images: not measured, the plan says so
  attn      TensorRT against ONNX Runtime CPU on 100 images, after the builds of every engine: not measured
Every engine, both sizes, the derived ones included, is checked against ONNX Runtime on build 1 before it is evaluated
(d5_attncheck.py, Taylan's decisions of 2026-12-17 after NV's finding). The plan stops if the unmatched share against
ONNX Runtime is above both 2 x the build 2 against build 1 share and 15%, or if |mAP TensorRT - mAP ONNX Runtime| is above
0.5 points where both exist. scripts/d5_gpu.py runs the GPU rows in this order, each under the lock; a latency round (one
size, one build index, the configurations in turn) is one lock.
Latency rows also give model-only with a CUDA Graph, an extra column next to model-only, once feature/latency-cuda-graph is
merged into master and master into this branch (Taylan's decision of 2026-12-17).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean, median

CONFIGS = ["fp32", "fp16", "int8-entropy", "int8-ultralytics"]
PRECISION = {"fp32": "fp32", "fp16": "fp16", "int8-entropy": "int8", "int8-ultralytics": "int8"}


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def stamp(run_id):
    return datetime.strptime(run_id.split("_")[-1] if not run_id[-3:-1] == "_r" else run_id.split("_")[-2], "%Y%m%d-%H%M%S")


def gaps(ids):
    t = sorted({stamp(i) for i in ids})
    return [(b - a).total_seconds() for a, b in zip(t, t[1:])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--shared-results", required=True, help="results folder of feature/d5-shared-eval")
    p.add_argument("--d5-results", default=str(Path(__file__).resolve().parent.parent / "results"), help="results folder of D5")
    args = p.parse_args()
    R, S, D = Path(args.results), Path(args.shared_results), Path(args.d5_results)
    builds = [r for f in ("D1.jsonl", "D2.jsonl") for r in rows(R / f) if "trt-build" in r["run_id"]]
    b640 = {pr: mean(r["build_time_s"] for r in builds if r["precision"] == pr) for pr in ("fp32", "fp16", "int8")}
    b1920 = {pr: mean(r["build_time_s"] for r in rows(R / "D2b.jsonl") if "trt-build" in r["run_id"] and r["precision"] == pr) for pr in ("fp32", "fp16", "int8")}
    quant = {"640": json.loads((R / "D2_quantize_entropy-n500.json").read_text())["total_s"],
             "1920": json.loads(next(R.glob("D2b_quantize_*n500.json")).read_text())["total_s"]}
    autocast = json.loads((D / "D5_fp16.json").read_text())["640x640"]["seconds"]
    ev = [r["run_id"] for r in rows(S / "D5_shared.jsonl") if "trt-eval" in r["run_id"]]
    eval_s = gaps(ev)[0]
    lat640 = median(gaps([r["run_id"] for r in rows(S / "D5_shared_ab.jsonl") if r["experiment"].startswith("D5ab2")]))
    lat1920 = median(gaps([r["run_id"] for r in rows(R / "D2b.jsonl") if "trt-latency" in r["run_id"]]))
    trials, fit, ultra, peak = {}, {}, {}, {}
    for size, hw in (("640", "640x640"), ("1920", "1088x1920")):
        recs = [json.loads(f.read_text()) for f in D.glob(f"D5_quantize_ultralytics_{hw}_n*.json")]
        recs = sorted((r for r in recs if r["timing_trial"]), key=lambda r: r["calibration"]["images"])
        n = [r["calibration"]["images"] for r in recs]
        t = [r["seconds"] for r in recs]
        slope = sum((a - mean(n)) * (b - mean(t)) for a, b in zip(n, t)) / sum((a - mean(n)) ** 2 for a in n)
        trials[size] = dict(zip(n, t))
        fit[size] = {"per_image_s": slope, "fixed_s": mean(t) - slope * mean(n)}
        ultra[size] = fit[size]["fixed_s"] + 500 * slope
        peak[size] = max((r["peak_rss_gib"] for r in recs if r.get("peak_rss_gib")), default=None)

    def engine_runs(configs, note=""):
        out = []
        for size, b in (("640", b640), ("1920", b1920)):
            for c in configs:
                out.append(("GPU", f"d5_run.py build --config {c} --size {size}", "3 builds, locked clock" + note, 3 * b[PRECISION[c]]))
                out.append(("GPU*", f"d5_run.py attn --config {c} --size {size}",
                            "build 1 against ONNX Runtime CPU, 100 images, mha kernels; stop rule of d5_attncheck.py" + note, None))
        for c in configs:
            out.append(("GPU", f"d5_run.py eval --config {c} --size 640", "build 1, val2017 5000" + note, eval_s))
        for size, t in (("640", lat640), ("1920", lat1920)):
            for c in configs:
                out.append(("GPU", f"d5_run.py latency --config {c} --size {size} --index 1..3",
                            "3 builds x 3 repeats x 1000, model-only also with a CUDA Graph" + note, 3 * t))
        return out

    done = [("CPU", "d5_export.py, d5_exclusions.py", "ONNX export and checks, both sizes (done)", None),
            ("CPU", "d5_calib.py", "500 images at both sizes, 128 AutoCast images (done)", None),
            ("CPU", "d5_fp16.py", "AutoCast 640x640, convert_to_f16 1088x1920 (done, measured)", autocast),
            ("CPU", "d5_quantize.py --variant ultralytics --images N", "timing trials, 640: N = "
             + ", ".join(map(str, trials["640"])) + "; 1920: N = " + ", ".join(map(str, trials["1920"])) + " (done, measured)",
             sum(sum(v.values()) for v in trials.values()))]
    def derived(recipe, note=""):
        return [("CPU", f"d5_derive.py --variant {recipe}", "1088x1920 INT8 configuration at 640x640, no new calibration" + note, None),
                ("GPU", f"d5_run.py build --config int8-{recipe}-attnfp16 --size 640", "2 builds (build 2 only for the attention check), locked clock" + note, 2 * b640["int8"]),
                ("GPU*", f"d5_run.py attn --config int8-{recipe}-attnfp16 --size 640",
                 "build 1 against ONNX Runtime CPU, 100 images, mha kernels; stop rule of d5_attncheck.py" + note, None),
                ("GPU", f"d5_run.py eval --config int8-{recipe}-attnfp16 --size 640", "build 1, val2017 5000" + note, eval_s),
                ("CPU*", f"d5_run.py ort --config int8-{recipe}-attnfp16 --size 640", "ONNX Runtime CPU, val2017 5000, under the lock" + note, None),
                ("CPU*", f"d5_run.py mapgate --config int8-{recipe}-attnfp16 --size 640", "mAP TensorRT - ONNX Runtime, stops above 0.5 points" + note, None)]

    day = [("GPU", f"d5_quantize.py --variant entropy --size {size}", "ONNX Runtime CUDA calibration", quant[size]) for size in ("640", "1920")]
    day += derived("entropy")
    day += engine_runs(["fp32", "fp16", "int8-entropy"])
    night = [("CPU*", f"d5_quantize.py --variant ultralytics --size {size}",
              f"CPU calibration (Ultralytics' recipe), under the lock, overnight; peak RAM {peak[size]:.1f} GiB in the trials", ultra[size])
             for size in ("640", "1920")]
    night += derived("ultralytics", ", overnight")
    night += [x for x in engine_runs(["int8-ultralytics"], ", overnight") if "latency" not in x[1]]
    # Taylan's decision of 2026-12-17: FP16 is measured again in the same night session, so that INT8 (Ultralytics' recipe)
    # and FP16 are compared within one session
    for size, t in (("640", lat640), ("1920", lat1920)):
        for c in ("fp16", "int8-ultralytics"):
            night.append(("GPU", f"d5_run.py latency --config {c} --size {size} --index 1..3",
                          "3 builds x 3 repeats x 1000, model-only also with a CUDA Graph, overnight" + (", again, same session as int8-ultralytics" if c == "fp16" else ""), 3 * t))

    print("| # | Blok | Kaynak | Komut | Ne | Süre (dk) |")
    print("|---:|---|---|---|---|---:|")
    i = 0
    for block, plan in (("yapıldı", done), ("GPU sırası gelince", day), ("en son, gece", night)):
        for res, cmd, what, s in plan:
            i += 1
            print(f"| {i} | {block} | {res} | `{cmd}` | {what} | {'ölçülmedi' if s is None else f'{s / 60:.0f}'} |")
    day_gpu = sum(s for res, _, _, s in day if res == "GPU")
    night_s = sum(s for _, _, _, s in night if s)
    print(f"\nGündüz bloğu, GPU toplamı (tahmin): {day_gpu / 60:.0f} dk, artı süresi ölçülmemiş ONNX Runtime eval'i (kilit altında)")
    print(f"Gece bloğu, kilit altında toplam (tahmin): {night_s / 60:.0f} dk, bunun {(ultra['640'] + ultra['1920']) / 60:.0f} dk'sı CPU calibration; "
          "artı süresi ölçülmemiş ONNX Runtime eval'i")
    print("Kaynak süreler (s):", json.dumps({"build_640": {k: round(v) for k, v in b640.items()}, "build_1920": {k: round(v) for k, v in b1920.items()},
                                           "quantize_entropy": {k: round(v) for k, v in quant.items()}, "autocast_640_measured": round(autocast),
                                           "ultralytics_trials_measured": {k: {f"n{n}": round(x, 1) for n, x in v.items()} for k, v in trials.items()},
                                           "ultralytics_fit": {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in fit.items()},
                                           "ultralytics_estimate_n500": {k: round(v) for k, v in ultra.items()},
                                           "ultralytics_peak_rss_gib": {k: round(v, 2) for k, v in peak.items()},
                                           "eval_640": round(eval_s), "latency_run_640": round(lat640), "latency_run_1920": round(lat1920)}))

if __name__ == "__main__":
    main()
