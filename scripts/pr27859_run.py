# License: AGPL-3.0, see LICENSES/AGPL-3.0.txt. Depends on or contains code of Ultralytics (https://github.com/ultralytics/ultralytics).
"""PR27859: the maintainer's question. Ultralytics' own TensorRT INT8 export of YOLO26m, without and with the head patch,
on the same calibration images in two orders. Run every step that uses the GPU or the CPU for long under scripts/gpu_run.sh:

  scripts/gpu_run.sh python scripts/pr27859_run.py run --case a16 --tree without

  setup                         worktree-private data/: links to COCO and weights, settings of Ultralytics
  run --case C --tree T         build (export + calibration order log), Q/DQ, FP32 score of the first image, then the
                                detection count on 100 val2017 images, and for default640 the val of both evaluations
  report                        table of results/PR27859_followup.jsonl

Trees (git worktrees of ~/ultralytics, nothing installed): without = merge-base of fix/e2e-topk-int8 with main (4d221e9bd),
with = the patch commit (446da929e). Both run from the main environment through PYTHONPATH, as D5c did.

Cases (format=engine, quantize=8, nms=False, batch=1, device=0; the same for both trees):
  a500 / a16     COCO train2017, the 500 images of the seed 0 list (selection.pick, the D2 and D5 list). a500: the images as
                 symlinks under their own names, so Ultralytics' loader draws its own order (sorted names, torch.randperm
                 with seed 0). a16: the first 16 images of that order, drawn in it.
  b500 / b16     the same list in this repository's order (first image 000000522195.jpg); b16 its first 16 images.
                 The loader's order cannot be set, so the symlinks carry a prefix: the i-th image is linked as
                 {randperm(n, seed 0)[i]:04d}_{name}. The dataset sorts by name, so the i-th image drawn is the i-th of the
                 order wanted. Only file names change, not Ultralytics' code or seed. 16 images: 500 do not fit the RAM.
  default640     no data=: Ultralytics' own default for the task, at 640x640.
The calibration order is logged by a spy on the dataloader (it only reads) and compared with the order wanted.
Rows go to results/PR27859_followup.jsonl, data and engines to data/pr27859/ (git ignored).
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAIN = Path.home() / "projects/dfine-tensorrt-quantization"
WORK = ROOT / "data" / "pr27859"
OUT = ROOT / "results" / "PR27859_followup.jsonl"
TREES = {"without": Path.home() / "ultralytics-wt/without", "with": Path.home() / "ultralytics-wt/with"}
PY, PY_YOLO = MAIN / ".condaenv/bin/python", MAIN / ".condaenv-yolo/bin/python"
SIZE = {"a500": [1088, 1920], "a16": [1088, 1920], "b500": [1088, 1920], "b16": [1088, 1920], "default640": [640, 640]}
N = {"a500": 500, "a16": 16, "b500": 500, "b16": 16}
MIN_FREE_GB = 1.5


def env(tree, online=False):
    e = dict(os.environ)
    e.update({"PYTHONPATH": f"{TREES[tree]}:{MAIN / 'data/ultralytics_pr/site'}", "PYTHONNOUSERSITE": "1",
              "YOLO_OFFLINE": "false" if online else "true", "YOLO_AUTOINSTALL": "false",
              "YOLO_CONFIG_DIR": str(WORK / "config"), "MPLCONFIGDIR": str(WORK / "config")})
    return e


def local_paths(text):
    """Paths relative to the repository root, or to ~ outside it, so that no row carries the home folder."""
    return text.replace(f"{ROOT}/", "").replace(str(Path.home()), "~")


def write(row):
    row = {"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row}
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "a") as f:
        f.write(local_paths(json.dumps(row)) + "\n")
    print(json.dumps(row)[:600])


def df():
    return subprocess.run(["df", "-BG", "/mnt/c"], capture_output=True, text=True).stdout.splitlines()[-1]


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2 ** 20


def sequences():
    """The images of the 500 list in this repository's order (b) and in Ultralytics' own draw order (a)."""
    import torch

    sys.path.insert(0, str(HERE))
    from selection import pick

    ours = pick("train2017", 500, 0)
    draw = torch.randperm(500, generator=torch.Generator().manual_seed(0)).tolist()
    return {"b": ours, "a": [sorted(ours)[i] for i in draw]}


def prepare(case):
    """Calibration folder and yaml of a case, returns (yaml path, expected names in draw order)."""
    import torch

    if case == "default640":
        return None, None
    n, seq = N[case], sequences()[case[0]][:N[case]]
    order = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
    d = WORK / "calib" / case
    (d / "images").mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(seq):
        link = d / "images" / (name if case == "a500" else f"{order[i]:04d}_{name}")
        if not link.exists():
            link.symlink_to(MAIN / "data/coco/train2017" / name)
    names = (MAIN / "data/d5a_yolo/coco-val.yaml").read_text().split("names:")[1]
    yaml = WORK / "calib" / f"{case}.yaml"
    yaml.write_text(f'path: "{d}"\ntrain: images\nval: images\nnames:{names}')
    assert len(list((d / "images").iterdir())) == n
    return yaml, seq


def setup(args):
    for name, target in (("coco", MAIN / "data/coco"), ("weights", MAIN / "data/weights")):
        link = ROOT / "data" / name
        if not link.exists():
            link.symlink_to(target)
    for sub in ("d5a_yolo/config",):
        (ROOT / "data" / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(MAIN / "data/d5a_yolo/coco-val.yaml", ROOT / "data/d5a_yolo/coco-val.yaml")
    if not (WORK / "config").exists():
        shutil.copytree(MAIN / "data/ultralytics_pr/config", WORK / "config")
    settings = next((WORK / "config").rglob("settings.json"))
    s = json.loads(settings.read_text())
    s["datasets_dir"] = str(WORK / "datasets")
    settings.write_text(json.dumps(s, indent=2))
    print("settings:", settings, {k: s.get(k) for k in ("datasets_dir", "sync")})


# --- export, run in the tree's environment ------------------------------------------------------------------------

def worker(args):
    """Export through Ultralytics' own code. A subclass of the calibration dataloader logs what it yields."""
    import numpy as np
    from ultralytics import YOLO
    from ultralytics.engine.exporter import Exporter

    log = Path("calib_order.txt")
    orig = Exporter.get_int8_calibration_dataloader

    def spy(self, prefix=""):
        dl = orig(self, prefix)
        base = type(dl)

        class Spy(base):
            def __iter__(s):
                for i, batch in enumerate(super().__iter__()):
                    with open(log, "a") as f:
                        f.write("\n".join(batch["im_file"]) + "\n")
                    if i == 0:
                        np.save("first.npy", batch["img"][0].numpy())
                    yield batch

        dl.__class__ = Spy
        Path("calib_info.json").write_text(json.dumps({
            "data": str(self.args.data), "split": self.args.split, "images": len(dl.dataset), "batches": len(dl), "batch": self.args.batch,
            "imgsz": list(self.imgsz), "first_files_of_dataset": [Path(p).name for p in dl.dataset.im_files[:3]]}))
        return dl

    Exporter.get_int8_calibration_dataloader = spy
    kw = {"data": args.data} if args.data else {}
    f = YOLO("yolo26m.pt").export(format="engine", quantize=8, imgsz=json.loads(args.size), batch=1, device=0, nms=False, **kw)
    print("EXPORTED", f)


def build(case, tree):
    d = WORK / "runs" / f"{case}_{tree}"
    if d.exists():
        shutil.move(d, d.with_name(f"{d.name}.old{int(time.time())}"))  # results are not deleted
    d.mkdir(parents=True)
    shutil.copyfile(MAIN / "data/weights/yolo26m.pt", d / "yolo26m.pt")
    yaml, seq = prepare(case)
    pre = {"disk": df(), "mem_available_gb": mem_available_gb()}
    cmd = [str(PY), str(Path(__file__).resolve()), "_export", "--size", json.dumps(SIZE[case])] + (["--data", str(yaml)] if yaml else [])
    t0, killed = time.perf_counter(), []
    p = subprocess.Popen(cmd, cwd=d, env=env(tree, online=case == "default640"), stdout=open(d / "export.log", "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)

    def watch():
        while p.poll() is None:
            free = mem_available_gb()
            if free < MIN_FREE_GB:
                killed.append(free)
                os.killpg(p.pid, signal.SIGKILL)
                return
            time.sleep(0.05)

    threading.Thread(target=watch, daemon=True).start()
    p.wait()
    row = {"kind": "export", "case": case, "tree": tree, "commit": subprocess.run(["git", "-C", str(TREES[tree]), "rev-parse", "HEAD"],
           capture_output=True, text=True).stdout.strip(), "exit": p.returncode, "seconds": time.perf_counter() - t0, **pre,
           "killed_low_memory_gb": killed[0] if killed else None, "log": str((d / "export.log").relative_to(ROOT))}
    if p.returncode:
        write({**row, "note": "no engine"})
        sys.exit(p.returncode)
    drawn = [Path(x).name.split("_", 1)[1] if case != "a500" and case != "default640" else Path(x).name
             for x in (d / "calib_order.txt").read_text().split()]
    row.update(json.loads((d / "calib_info.json").read_text()))
    row.update({"first_image": drawn[0], "images_drawn": len(drawn), "order_matches_wanted": drawn == seq if seq else None,
                "first_drawn_names": drawn[:3]})
    write(row)
    postprocess(case, tree, d)
    return d


def postprocess(case, tree, d):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    g = onnx.load(str(d / "yolo26m.int8.onnx"), load_external_data=False).graph
    init = {i.name: i for i in g.initializer}
    const = {n.output[0]: n.attribute[0].t for n in g.node if n.op_type == "Constant" and n.attribute}
    q, score = [], {}
    for n in g.node:
        if n.op_type == "QuantizeLinear":
            t = n.input[0]
            q.append(t)
            if t.startswith("/model.23/") and "cv" not in t.split("/")[2]:  # the head's score path, as d5c_ultra qdq
                score[t.split("/")[-1]] = 127 * float(numpy_helper.to_array(init[n.input[1]] if n.input[1] in init else const[n.input[1]]).max())
    s = ort.InferenceSession(str(d / "yolo26m.onnx"), providers=["CPUExecutionProvider"])
    x = np.load(d / "first.npy").astype(np.float32)[None] / 255
    first = float(s.run(None, {s.get_inputs()[0].name: x})[0][0, :, 4].max())
    write({"kind": "qdq", "case": case, "tree": tree, "qdq_pairs": len(q), "score_path_qdq_pairs": len(score),
           "score_path_qdq": score, "score_cap_from_scales": min(score.values()) if score else None,
           "first_image_fp32_highest_score": first})
    raw = (d / "yolo26m.engine").read_bytes()  # Ultralytics' header: 4-byte little-endian length and JSON, then the engine
    n = int.from_bytes(raw[:4], "little")
    (d / "plain.engine").write_bytes(raw[4 + n:])
    (d / "plain.json").write_text(json.dumps({
        "precision": "int8", "tf32": "on", "quant_method": f"ultralytics-{tree}-export", "calib_images": json.loads((d / "calib_info.json").read_text())["images"],
        "calib_method": "entropy", "engine_size_mb": len(raw[4 + n:]) / 2 ** 20, "build_time_s": None, "onnx_opset": None,
        "layer_precision_summary": "not available: Ultralytics builds without ProfilingVerbosity.DETAILED", "tag": f"pr27859-{case}-{tree}",
        "build_run_id": f"ultralytics-export-{tree}-{case} (data/pr27859/runs/{d.name}/export.log)", "note": "Ultralytics' export, header removed"}))


# --- measurements -------------------------------------------------------------------------------------------------

def count(case, tree, d):
    """Detections with score >= 0.5 and the highest score on the 100 val2017 images of D5b, in the YOLO environment."""
    e = dict(os.environ, PYTHONNOUSERSITE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", PYTHONPATH=str(HERE),
             YOLO_CONFIG_DIR=str(ROOT / "data/d5a_yolo/config"), MPLCONFIGDIR=str(ROOT / "data/d5a_yolo/config"))
    p = subprocess.run([str(PY_YOLO), str(Path(__file__).resolve()), "_count", "--engine", str(d / "plain.engine"),
                        "--size", "640" if case == "default640" else "1920"], env=e, capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-2000:], p.stderr[-3000:])
        sys.exit(p.returncode)
    write({"kind": "count", "case": case, "tree": tree, "images": 100, **json.loads(p.stdout.splitlines()[-1])})


def worker_count(args):
    import torch

    import pipeline
    from common import COCO_DIR
    from d5_yolo import use_size
    from selection import pick
    from yolo_pipeline import OUTPUTS

    use_size(args.size)
    load, prepare_, decode = pipeline.model_functions(pipeline.model_spec("yolo26m"), None)
    b = pipeline.TrtBackend(Path(args.engine), outputs=OUTPUTS)
    n = top = 0
    with torch.inference_mode():
        for name in pick("val2017", 100, 0):
            x, meta = prepare_(load(COCO_DIR / "val2017" / name))
            labels, boxes, scores = decode((b(x[None].cuda())[0].float().cpu(),), meta[None])
            n += int((scores[0] >= 0.5).sum())
            top = max(top, float(scores[0].max()) if len(scores[0]) else 0.0)
    print(json.dumps({"detections_score_ge_0_5": n, "max_score": top}))


def val640(case, tree, d):
    """mAP50-95 on COCO val2017: Ultralytics' own val of its engine (as D5c) and eval_coco.py (pycocotools) on the plain engine."""
    code = ("from ultralytics import YOLO\nimport json\n"
            f"m = YOLO({str(d / 'yolo26m.engine')!r}).val(data={str(MAIN / 'data/d5a_yolo/coco-val.yaml')!r}, imgsz=640, batch=1, "
            "device=0, plots=False, verbose=False)\nprint('METRICS', json.dumps({'map50_95': float(m.box.map), 'map50': float(m.box.map50)}))\n")
    p = subprocess.run([str(PY), "-c", code], cwd=d, env=env(tree), capture_output=True, text=True)
    (d / "val.log").write_text(p.stdout + p.stderr)
    line = [x for x in p.stdout.splitlines() if x.startswith("METRICS ")]
    if p.returncode or not line:
        print((p.stdout + p.stderr)[-3000:])
        sys.exit(p.returncode or 1)
    write({"kind": "ultralytics-val", "case": case, "tree": tree, "data": "COCO val2017, 5000 images", **json.loads(line[0][8:])})
    e = dict(os.environ, PYTHONNOUSERSITE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
             YOLO_CONFIG_DIR=str(ROOT / "data/d5a_yolo/config"), MPLCONFIGDIR=str(ROOT / "data/d5a_yolo/config"))
    p = subprocess.run([str(PY_YOLO), str(HERE / "eval_coco.py"), "--backend", "tensorrt", "--engine", str(d / "plain.engine"), "--model", "yolo26m",
                        "--experiment", "PR27859", "--precision", "int8", "--tf32", "on", "--note", f"{case} {tree}", "--out", str(OUT)],
                       cwd=ROOT, env=e, capture_output=True, text=True)
    (d / "eval_coco.log").write_text(p.stdout + p.stderr)
    if p.returncode:
        print((p.stdout + p.stderr)[-3000:])
        sys.exit(p.returncode)


def run(args):
    d = build(args.case, args.tree)
    count(args.case, args.tree, d)
    if args.case == "default640":
        val640(args.case, args.tree, d)


def last(rows, kind, case, tree):
    return next((r for r in reversed(rows) if r.get("kind") == kind and r.get("case") == case and r.get("tree") == tree), None)


def four_cases(rows, f):
    """The four cases of the report side by side. The 640 row with 500 images is D5c's, read from results/ and not re-run."""
    old = [json.loads(x) for x in (ROOT / "results/D5c_ultra.jsonl").read_text().splitlines()]
    fi = next(r for r in json.loads((ROOT / "results/D5c_firstimage.json").read_text())["rows"] if r["source"] == "Ultralytics main" and r["size"] == "640x640")
    cu = [json.loads(x) for x in (ROOT / "results/D5cU.jsonl").read_text().splitlines()]
    cell = {}
    for tree, name in (("main", "without"), ("patched", "with")):
        n = len(next(r for r in old if r["kind"] == "qdq" and r["tree"] == tree and r["size"] == "640")["onnx_files"]["yolo26m.int8.onnx"]["score_path_qdq"])
        v = next(r for r in old if r["kind"] == "ultralytics-val" and r["tree"] == tree)["map50_95"]
        c = next(r for r in reversed(cu) if f"ultra-{tree}-640_trt-eval" in r["run_id"] and r.get("status") == "valid")["map50_95"]
        cell[name, "c2"] = f"first `{fi['first']}` (FP32 {f(fi['first_image_highest_score'])}), cap {f(fi['score_cap']) if n else '–'}, Q/DQ {n}, mAP {f(v)} / {f(c)}"
    for case in ("default640", "a16", "b16", "b500"):
        for tree in TREES:
            e, q, c = (last(rows, k, case, tree) for k in ("export", "qdq", "count"))
            s = f"first `{e['first_image']}` (FP32 {f(q['first_image_fp32_highest_score'])}), top score {f(c['max_score'])}, cap {f(q['score_cap_from_scales'])}, {c['detections_score_ge_0_5']} detections, Q/DQ {q['score_path_qdq_pairs']}"
            if case == "default640":
                v, p = last(rows, "ultralytics-val", case, tree), next(r for r in reversed(rows) if r.get("kind") is None and r.get("note", "").endswith(f"{case} {tree}"))
                s += f", mAP {f(v['map50_95'])} / {f(p['map50_95'])}"
            cell[tree, case] = s
    print("| Case | without | with |")
    print("|---|---|---|")
    for key, label in (("default640", "1. 640x640, default calibration (coco8, 4 images)"), ("c2", "2. 640x640, 500 images (D5c, not re-run)"),
                       ("a16", "3. 1088x1920, A: main's own order of the 500, 16 images"), ("b16", "4. 1088x1920, B: first image 000000522195.jpg, 16 images"),
                       ("b500", "5. 1088x1920, B: first image 000000522195.jpg, 500 images")):
        print(f"| {label} | {cell['without', key]} | {cell['with', key]} |")


def paths(args):
    """One-off, Taylan's decision of 20 December: rewrite the rows already in the results file with local_paths."""
    OUT.write_text("".join(local_paths(x) + "\n" for x in OUT.read_text().splitlines()))


def report(args):
    """Markdown tables from the rows; nothing is typed by hand. Rows of earlier phases are read from results/ with their source."""
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    f = lambda v, n=4: "–" if v is None else f"{v:.{n}f}"
    if args.case == "cases":
        return four_cases(rows, f)
    print("| Case | Size | Tree | First image drawn | Its FP32 top score | Engine's top score | Cap from the Q/DQ scales | Detections >= 0.5 (100 val) | Q/DQ on the score path | Calibration images |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for case in ("default640", "a16", "b16", "a500", "b500"):
        for tree in TREES:
            e, q, c = (last(rows, k, case, tree) for k in ("export", "qdq", "count"))
            if e is None or e["exit"]:
                why = f"not built: memory guard stopped it at {e['killed_low_memory_gb']:.2f} GB free" if e and e.get("killed_low_memory_gb") else "not run"
                print(f"| {case} | {SIZE[case][0]}x{SIZE[case][1]} | {tree} | {why} |||||||")
            else:
                print(f"| {case} | {SIZE[case][0]}x{SIZE[case][1]} | {tree} | `{e['first_image']}` | {f(q['first_image_fp32_highest_score'])} | {f(c['max_score'])} | {f(q['score_cap_from_scales'])} | "
                      f"{c['detections_score_ge_0_5']} | {q['score_path_qdq_pairs']} | {e['images']} |")
    print()
    print("Existing rows of D5c (500 images at 640x640, Ultralytics main at 144501dd7, `results/D5c_ultra.jsonl`, `D5c_firstimage.json`, `D5cU.jsonl`; not re-run):")
    print()
    print("| Tree | First image | Its FP32 top score | Cap from the Q/DQ scales | Q/DQ on the score path | mAP50-95, Ultralytics val | mAP50-95, pycocotools |")
    print("|---|---|---:|---:|---:|---:|---:|")
    old = [json.loads(x) for x in (ROOT / "results/D5c_ultra.jsonl").read_text().splitlines()]
    fi = next(r for r in json.loads((ROOT / "results/D5c_firstimage.json").read_text())["rows"] if r["source"] == "Ultralytics main" and r["size"] == "640x640")
    cu = [json.loads(x) for x in (ROOT / "results/D5cU.jsonl").read_text().splitlines()]
    for tree, name in (("main", "without"), ("patched", "with")):
        q = next(r for r in old if r["kind"] == "qdq" and r["tree"] == tree and r["size"] == "640")["onnx_files"]["yolo26m.int8.onnx"]
        v = next(r for r in old if r["kind"] == "ultralytics-val" and r["tree"] == tree)
        c = next(r for r in reversed(cu) if f"ultra-{tree}-640_trt-eval" in r["run_id"] and r.get("status") == "valid")
        n = len(q["score_path_qdq"])
        print(f"| {name} | `{fi['first']}` | {f(fi['first_image_highest_score'])} | {f(fi['score_cap']) if n else '–'} | {n} | {f(v['map50_95'])} | {f(c['map50_95'])} |")
    print()
    print("| default640 | mAP50-95, Ultralytics val | mAP50-95, pycocotools |")
    print("|---|---:|---:|")
    for tree in TREES:
        v = last(rows, "ultralytics-val", "default640", tree)
        p = next((r for r in reversed(rows) if r.get("kind") is None and r.get("note", "").endswith(f"default640 {tree}")), None)
        print(f"| {tree} | {f(v['map50_95'])} | {f(p['map50_95'])} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["setup", "run", "report", "paths", "_export", "_count"])
    p.add_argument("--case", choices=list(SIZE) + ["cases"])
    p.add_argument("--tree", choices=list(TREES))
    p.add_argument("--size")
    p.add_argument("--data")
    p.add_argument("--engine")
    a = p.parse_args()
    {"setup": setup, "run": run, "report": report, "paths": paths, "_export": worker, "_count": worker_count}[a.step](a)


if __name__ == "__main__":
    main()
