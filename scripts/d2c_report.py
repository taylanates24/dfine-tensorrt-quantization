"""Tables of the D2c report, from results/ only.

  python scripts/d2c_report.py [map|scales|first|all]
  python scripts/d2c_report.py kept <D2 final ONNX>      (writes results/D2c_kept_tensors.json, needed by "scales")

  map     640x640 val2017 mAP of D2 final calibrated with three first images, TensorRT build 1 and ONNX Runtime
  scales  per block, the activation thresholds (127 x scale) of the two new calibrations against D2's, over the tensors that
          stay quantized in D2 final; "encoder, first half" is where F1920c found the 1920x1088 loss
  first   the three first images (results/D2c_first_images.json)
"""

import json
import sys
from statistics import median

from common import RESULTS_DIR

FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
FIRST = ("high", "typical")


def f(v, n=4):
    return "–" if v is None else f"{v:.{n}f}".replace(".", ",")


def jsonl(name):
    path = RESULTS_DIR / name
    return [json.loads(x) for x in open(path)] if path.exists() else []


def load(name):
    return json.loads((RESULTS_DIR / name).read_text())


def maps():
    trt = lambda name, key: next((r for r in reversed(jsonl(name)) if f"-{key}-b1_trt-eval_" in r["run_id"] and r["status"] == "valid"), None)
    ort = lambda name, key: next((r for r in reversed(jsonl(name)) if r["onnx"].endswith(f"int8_{key}.onnx")), None)
    rows = [("D2", trt("D2_kademeli.jsonl", FINAL), ort("D2_kademeli_ort.jsonl", FINAL))]
    return rows + [(k, trt("D2c.jsonl", f"{FINAL}-first-{k}"), ort("D2c_ort.jsonl", f"{FINAL}-first-{k}")) for k in FIRST]


def map_table():
    fp16 = next(r for r in jsonl("D1.jsonl") if "fp16_tf32-on-autocast_trt-eval" in r["run_id"])["map50_95"]
    rows, first = maps(), load("D2c_first_images.json")
    b = rows[0]
    out = [f"FP16: {f(fp16)}.", "", "| İlk görüntü | Görüntünün en yüksek skoru | mAP ONNX Runtime | D2'ye göre (puan) | mAP TensorRT, build 1 | D2'ye göre (puan) | FP16'ya göre (puan) | run_id |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for k, t, o in rows:
        if t and o:
            d = lambda x, y: "–" if k == "D2" else f((x["map50_95"] - y["map50_95"]) * 100, 2)
            out.append(f"| {k} | {f(first[k.lower()]['score'])} | {f(o['map50_95'])} | {d(o, b[2])} | {f(t['map50_95'])} | {d(t, b[1])} | {f((t['map50_95'] - fp16) * 100, 2)} | `{t['run_id']}` |")
    return "\n".join(out)


def block(t):
    if "/backbone/" in t or t.startswith("images"):
        return "backbone"
    if "/encoder/" in t:
        second = any(x in t for x in ("pan_blocks", "downsample_convs"))
        return "encoder, ikinci yarı (PAN)" if second else "encoder, ilk yarı"
    return "decoder"


def scales_table():
    kept = set(load("D2c_kept_tensors.json")["tensors"])
    base = load("D2_quantize_entropy-n500.json")["activation_scales"]
    out = ["| İlk görüntü | Blok | Tensör | Eşiği değişen | Medyan oran | En küçük oran | En büyük oran | %5'ten çok değişen |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k in FIRST:
        new = load(f"D2c_quantize_entropy-n500-first-{k}.json")["activation_scales"]
        assert set(new) == set(base)
        assert kept <= set(base)
        groups = {}
        for t in sorted(kept):
            groups.setdefault(block(t), []).append(new[t] / base[t])
        for b in ("backbone", "encoder, ilk yarı", "encoder, ikinci yarı (PAN)", "decoder"):
            r = groups.get(b)
            if r:
                out.append(f"| {k} | {b} | {len(r)} | {sum(x != 1 for x in r)} | {f(median(r), 3)} | {f(min(r), 3)} | {f(max(r), 3)} | {sum(abs(x - 1) > 0.05 for x in r)} |")
    return "\n".join(out)


def write_kept(path):
    """Activation tensors that still have a Q/DQ pair in D2 final; its scales must be the ones D2's calibration recorded."""
    import hashlib
    from pathlib import Path

    import onnx

    from d2_quantize import qdq_facts

    record, base = load(f"D2_kademeli_quantize_{FINAL}.json"), load("D2_quantize_entropy-n500.json")["activation_scales"]
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert sha == record["output_sha256"], "not D2 final"
    scales = qdq_facts(onnx.load(path))["activation_scales"]
    assert all(base[t] == v for t, v in scales.items())
    (RESULTS_DIR / "D2c_kept_tensors.json").write_text(json.dumps({"onnx": record["output"], "sha256": sha, "tensors": sorted(scales)}, indent=1) + "\n")
    print(len(scales), "of", len(base), "activation tensors stay quantized in D2 final")


def first_table():
    d = load("D2c_first_images.json")
    return "\n".join(["| Ad | Görüntü | En yüksek skor | 500 içinde alttan sıra |", "|---|---|---:|---:|",
                      *(f"| {k} | `{d[x]['file']}` | {f(d[x]['score'])} | {d[x]['rank_from_below']} |" for k, x in (("D2", "d2"), ("high", "high"), ("typical", "typical")))])


if __name__ == "__main__":
    if sys.argv[1:2] == ["kept"]:
        write_kept(sys.argv[2])
        sys.exit()
    tables = {"map": map_table, "scales": scales_table, "first": first_table}
    for k in sys.argv[1:] if sys.argv[1:] not in ([], ["all"]) else tables:
        print(tables[k]() + "\n")
