"""NV tables, from results/NV_mha_runs.jsonl and results/NV_mha_separate_process.jsonl.

  main      condition x (TensorRT version, fused attention kernel, relative L2 error against NumPy and ONNX Runtime,
            wrong builds out of 3, the closest single wrong reading of V or K for a wrong engine), for --labels
  separate  the default case built once in each of 3 new Python processes, per TensorRT version
"""

import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def rows(name):
    return [json.loads(x) for x in open(RESULTS / name)]


def f(v, n=4):
    return f"{v:.{n}f}".replace(".", ",")


def kernels(builds):
    ks = sorted({x["kernel"] for b in builds for x in b["mha_layers"]})
    return ", ".join(f"`{k}`" for k in ks) if ks else "fusion yok"


def misread(builds):
    c = [b["closest_misread"][0] for b in builds if b.get("closest_misread")]
    if not c:
        return ""
    err, name = c[0]
    return f"{name.replace('written', 'yazılış').replace('read', 'okunuş')} ({f(err)})" if err < 0.05 else f"tek okumayla açıklanmıyor (en yakın {f(err)})"


def main_table(labels):
    data = {(r["label"], r["condition"]): r for r in rows("NV_mha_runs.jsonl")}
    conds = list(dict.fromkeys(c for (l, c) in data if l in labels))
    print("| Koşul | TensorRT | Füzyon kernel'i | Hata (NumPy'a göre, göreli L2) | Hata (ONNX Runtime'a göre) | 3 build'de hatalı | Çıktının uyduğu yanlış okuma |")
    print("|---|---|---|---:|---:|---:|---|")
    for c in conds:
        for l in labels:
            r = data.get((l, c))
            if not r:
                continue
            if r["status"] != "valid":
                print(f"| {c} | {l} | koşu başarısız | | | | |")
                continue
            b = r["builds"]
            e = sorted(x["error_vs_numpy"] for x in b)
            o = sorted(x["error_vs_onnxruntime"] for x in b)
            span = lambda v: f(v[0]) if v[0] == v[-1] else f"{f(v[0])}–{f(v[-1])}"
            print(f"| {c} | {r['tensorrt']} | {kernels(b)} | {span(e)} | {span(o)} | {r['wrong_builds']}/{len(b)} | {misread(b)} |")


def separate():
    print("| TensorRT | Süreç | Füzyon kernel'i | Hata (NumPy'a göre) | Hatalı |\n|---|---:|---|---:|---|")
    count = {}
    for r in rows("NV_mha_separate_process.jsonl"):
        v = r["tensorrt"]
        count[v] = count.get(v, 0) + 1
        b = r["builds"][0]
        print(f"| {v} | {count[v]} | {kernels([b])} | {f(b['error_vs_numpy'])} | {'evet' if b['wrong'] else 'hayır'} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["main", "separate"])
    p.add_argument("--labels", nargs="+", default=["trt11-v2", "trt10"])
    a = p.parse_args()
    main_table(a.labels) if a.table == "main" else separate()


if __name__ == "__main__":
    main()
