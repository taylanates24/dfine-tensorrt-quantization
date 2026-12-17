"""Markdown tables of the batch 1, 4 and 8 measurements: speed next to accuracy, and the output check."""

import re
from collections import defaultdict
from statistics import median

from d2_kademeli import accuracy, block_times, fp16_reference, jsonl

TAGS = ["encoder-noattn-entropy-n500", "encoder-decoder-noattn-nocoord-entropy-n500"]


def f(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")


def spread(rows, pick):
    """(median, smallest, largest) over the builds of the median over the repeats, newest session of each build."""
    sessions = defaultdict(list)
    for r in rows:
        sessions[r["run_id"].rsplit("_r", 1)[0]].append(pick(r))
    builds = {re.sub(r"_\d{8}-\d{6}$", "", k): median(v) for k, v in sorted(sessions.items(), key=lambda x: x[0][-15:])}
    v = list(builds.values())
    return median(v), min(v), max(v)


def rows(tag, batch):
    if batch == 1:
        return [r for r in jsonl("D2_kademeli.jsonl") if r["status"] == "valid" and r["lat_model_median_ms"] is not None
                and (r["precision"] == "fp16" if tag is None else f"tf32-on-{tag}-b" in r["run_id"])]
    return [r for r in jsonl("D2_batch.jsonl") if r["status"] == "valid" and r["lat_model_median_ms"] is not None
            and f"tf32-on-{tag or 'autocast'}-bs{batch}-b" in r["run_id"]]


def main():
    ref = fp16_reference()[0]
    print("| Batch | Yapılandırma | Batch süresi, model-only (ms) | Görüntü başına model-only (ms) [build aralığı] | Görüntü başına end-to-end (ms) | "
          "Throughput (görüntü/s) | FP16'ya göre model-only | FP16'ya göre end-to-end | mAP50-95 farkı, batch 1 (puan) | Kabul |")
    print("|---:|---|" + "---:|" * 8)
    for batch in (1, 4, 8):
        base = None
        for tag in (None, *TAGS):
            rs = rows(tag, batch)
            m = spread(rs, lambda r: r["lat_model_median_ms"])
            e = spread(rs, lambda r: r["lat_e2e_median_ms"])
            t = spread(rs, lambda r: r["throughput"])
            base = base or (m[0], e[0])
            gap = (accuracy(tag)[0]["map50_95"] - ref) * 100 if tag else 0
            dm, de = (m[0] / base[0] - 1) * 100, (e[0] / base[1] - 1) * 100
            ok = "" if tag is None else "evet" if gap >= -0.5 and dm <= -10 else "hayır"
            print(f"| {batch} | {tag or 'FP16 referansı'} | {f(m[0])} | {f(m[0] / batch)} [{f(m[1] / batch)}–{f(m[2] / batch)}] | {f(e[0] / batch)} | {f(t[0], 0)} | "
                  f"%{f(dm, 1)} | %{f(de, 1)} | {f(gap, 2)} | {ok} |")
    print("\n| Batch | Yapılandırma | GPU belleği (MiB) | Engine dosyası (MiB) |\n|---:|---|---:|---:|")
    for batch in (1, 4, 8):
        for tag in (None, *TAGS):
            rs = rows(tag, batch)
            mem = spread([r for r in rs if r["run_id"].endswith("_r1")], lambda r: r["gpu_mem_mb"])
            size = spread(rs, lambda r: r["engine_size_mb"])
            print(f"| {batch} | {tag or 'FP16 referansı'} | {f(mem[0], 0)} | {f(size[0], 1)} |")
    print("\n| Batch | Yapılandırma | Batch 1'in tespiti (skor ≥ 0,5) | Batch N'de bulunan | Batch N'de fazladan | Karşılaştırma: batch 1'in 2. build'inde bulunan | "
          "Orada fazladan | NaN/inf |\n|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in jsonl("D2_batch_check.jsonl"):
        if r["status"] == "valid":
            a, b = r["batchN_against_batch1"], r["batch1_build2_against_batch1"]
            print(f"| {r['batch']} | {r['tag']} | {a['detections_batch1']} | {a['found_again']} | {a['new_detections']} | {b['found_again']} | {b['new_detections']} | {a['non_finite']} |")
    print("\n| Batch | Yapılandırma | Backbone (ms) | Encoder (ms) | Decoder (ms) | Toplam (ms) |\n|---:|---|---:|---:|---:|---:|")
    for batch in (1, 4, 8):
        for tag in (None, *TAGS):
            name = tag or "autocast"
            b = block_times((rf"tf32-on-{name}-b\d_" if tag else r"D1b?_dfine-m_fp16") if batch == 1 else rf"D2_batch_dfine-m_.*tf32-on-{name}-bs{batch}-b")
            if b:
                print(f"| {batch} | {tag or 'FP16 referansı'} | " + " | ".join(f(b[x]) for x in ("backbone", "encoder", "decoder")) + f" | {f(sum(b.values()))} |")
    print("\n| Batch | Yapılandırma | mAP run_id | Latency run_id (`_r1`–`_r3`) |\n|---:|---|---|---|")
    for batch in (1, 4, 8):
        for tag in (None, *TAGS):
            newest = {}
            for x in sorted({r["run_id"].rsplit("_r", 1)[0] for r in rows(tag, batch)}, key=lambda x: x[-15:]):
                newest[re.sub(r"_\d{8}-\d{6}$", "", x)] = x
            e = "`D1_dfine-m_fp16_tf32-on-autocast_trt-eval_20261216-085134`" if tag is None else f"`{accuracy(tag)[0]['run_id']}`"
            print(f"| {batch} | {tag or 'FP16 referansı'} | {e if batch == 1 else 'ölçülmedi'} | " + "<br>".join(f"`{v}`" for v in newest.values()) + " |")


if __name__ == "__main__":
    main()
