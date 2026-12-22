"""Markdown tables of the EK step 3 (3a scale swaps at 640, 3b first image at 1920) from results/ only."""
import json
from common import RESULTS_DIR


def jl(name):
    p = RESULTS_DIR / name
    return [json.loads(x) for x in open(p)] if p.exists() else []


def f(v, n=4):
    return f"{v:.{n}f}".replace(".", ",")


def d2c():
    ort = {r["label"]: r for r in jl("EK_d2c_ort.jsonl")}
    ref = {r["label"].split()[-1]: r for r in jl("D2c_ort.jsonl")}
    trt = {}
    for r in jl("EK.jsonl"):
        if "d2c-swap-" in r["run_id"] and "_trt-eval_" in r["run_id"] and r["status"] == "valid":
            trt[r["run_id"].split("d2c-swap-")[1].split("-b1")[0]] = r
    d = json.loads((RESULTS_DIR / "EK_d2c_scales.json").read_text())
    print(f"Karşılaştırılan tensör: {d['compared']} (yalnızca birinde olan: {len(d['only_in_high']) + len(d['only_in_typical'])}), scale'i değişen: {sum(r['relative_change'] > 0 for r in d['ranked'])}.\n")
    print("| Takas (first-high modelinde scale'leri first-typical'dan alınan) | Tensör | mAP ORT | mAP TensorRT build 1 | Kayıt |\n|---|---:|---:|---:|---|")
    for n, lab in [("all", "hepsi (kontrol)"), ("top10", "en çok değişen ilk 10"), ("top30", "en çok değişen ilk 30"), ("dec", "decoder bloğu"),
                   ("enc", "encoder bloğu"), ("bb", "backbone çıkışları")]:
        s = json.loads((RESULTS_DIR / f"EK_d2c_swap_{n}.json").read_text())
        o = ort[f"onnxruntime swap-{n}"]["map50_95"]
        t = trt.get(n)
        print(f"| {lab} | {s['tensors_swapped']} | {f(o)} | {f(t['map50_95']) if t else 'ölçülmedi'} | `results/EK_d2c_swap_{n}.json`, `results/EK_d2c_ort.jsonl`" + (f", `{t['run_id']}`" if t else "") + " |")


def b3():
    ort = {r["label"]: r for r in jl("EK_d2c1920_ort.jsonl")}
    runs = {}
    for r in jl("EK.jsonl"):
        if "first-" in r["run_id"] and "_trt-eval_" in r["run_id"] and r["status"] == "valid" and "1920" in r["run_id"]:
            runs[r["run_id"].split("first-")[1].split("-b1")[0]] = r
    fp16 = [r for r in jl("F1920c.jsonl") if "fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-eval" in r["run_id"] and r["status"] == "valid"][-1]["map50_95"]
    ch = json.loads((RESULTS_DIR / "EK_d2c1920_first_images.json").read_text())
    print("| İlk görüntü | Dosya | mAP TensorRT build 1 | FP16'ya göre kayıp (puan) | AP small | mAP ONNX Runtime | run_id |\n|---|---|---:|---:|---:|---:|---|")
    for k in ("high", "typical"):
        r, o = runs[k], ort[f"onnxruntime first-{k} 1920"]
        print(f"| {k} | {ch[k]['file']} | {f(r['map50_95'])} | {f((fp16 - r['map50_95']) * 100, 2)} | {f(r['ap_small'])} | {f(o['map50_95'])} | `{r['run_id']}` |")


if __name__ == "__main__":
    import sys
    {"d2c": d2c, "b3": b3}[sys.argv[1]]()
