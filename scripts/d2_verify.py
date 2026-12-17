"""Check that the D2 files survived the 11:51 restart of 16 December 2026. Writes results/D2_verify.json.

ONNX models: sha256 against the quantization record, onnx.checker, and an ONNX Runtime session. Engines: size against
the results row, deserialization, and one inference with finite outputs. JSON and JSONL files: every one must parse.
The D1 files that D2 depends on are checked too (read only).
"""

import hashlib
import json

import onnx
import onnxruntime as ort
import torch
from PIL import Image

from common import COCO_DIR, RESULTS_DIR, ROOT, now
from pipeline import TrtBackend, preprocess
from selection import pick

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    out = {"date": now().isoformat(timespec="seconds"), "onnx": {}, "engines": {}, "bad_json": []}
    d1 = [json.loads(x) for x in open(RESULTS_DIR / "D1.jsonl")]
    known = {"engines/dfine-m_fp32.onnx": json.loads((RESULTS_DIR / "onnx_export_D1.json").read_text())["sha256"]}
    for f in sorted(RESULTS_DIR.glob("D2_quantize_*.json")):
        q = json.loads(f.read_text())
        known[q["output"]] = q["output_sha256"]
    for path, expected in known.items():
        onnx.checker.check_model(str(ROOT / path))
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        ort.InferenceSession(str(ROOT / path), so, providers=["CPUExecutionProvider"])
        out["onnx"][path] = {"sha256_ok": sha(ROOT / path) == expected, "loads": True}

    with Image.open(COCO_DIR / "val2017" / pick("val2017", 1, 0)[0]) as img:
        x = preprocess(img)[None].cuda()
    d2 = [json.loads(v) for v in open(RESULTS_DIR / "D2.jsonl")]
    fp16 = "D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515"
    for r in [r for r in d1 if r["run_id"] == fp16] + [r for r in d2 if "_trt-build_" in r["run_id"] and r["status"] == "valid"]:
        path = ROOT / "engines" / f"{r['run_id']}.engine"
        with torch.inference_mode():
            result = TrtBackend(path)(x)
        out["engines"][r["run_id"]] = {
            "size_ok": path.stat().st_size / 2**20 == r["engine_size_mb"], "runs": True,
            "finite": bool(all(t.isfinite().all() for t in result)),
            "sidecar_ok": json.loads(path.with_suffix(".json").read_text())["build_run_id"] == r["run_id"],
            "layer_dump_ok": json.loads((RESULTS_DIR / "layers" / f"{r['run_id']}.json").read_text())["run_id"] == r["run_id"],
        }
    for f in [*RESULTS_DIR.glob("D2*.json*"), *RESULTS_DIR.glob("D2_*/*.json"), *(ROOT / "data/detections").glob("D2*.json")]:
        try:
            [json.loads(v) for v in open(f)] if f.suffix == ".jsonl" else json.loads(f.read_text())
        except ValueError as e:
            out["bad_json"].append(f"{f.name}: {e}")
    (RESULTS_DIR / "D2_verify.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
