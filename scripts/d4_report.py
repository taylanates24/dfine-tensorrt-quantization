"""Markdown tables of the D4 report, from results/ only.

  main     configuration x (INT8 nodes, mAP at 640 in TensorRT and ONNX Runtime, change against FP16, then per input size
           the model-only latency median with the range over the builds, the time against FP16 and the acceptance; the
           end-to-end median, the 1920x1088 mAP for information, Reformat layers and their time at 640)
  blocks   time per block (IProfiler) for both input sizes
  levels   builder optimization level 3 against 5 for the FP16 reference and the INT8 configurations, both input sizes
  size     engine size breakdown (results/D4_engine_size.jsonl, newest row per engine) and GPU memory after loading

Latency comes from one round (--round, default the newest round that measured every member it needs). A round is the
set of latency rows whose note carries the same 'D4 round <id>'.

Acceptance (D4 and D4 ek 1): mAP50-95 at 640x640 at most 0.5 points below the FP16 reference (0.5223), and per input
size a model-only median at least 10% shorter than the FP16 engines of that size measured in the same round. The
1920x1088 mAP is for information only and compared only with the other 1920x1088 values.
"""

import argparse
import json
import re
from collections import defaultdict
from statistics import median

from common import RESULTS_DIR
from d2_kademeli import jsonl

FP16_MAP_RUN = "D1_dfine-m_fp16_tf32-on-autocast_trt-eval_20261216-085134"
D2_FINAL = "encoder-decoder-noattn-nocoord-entropy-n500"
HI = "1920x1088"
BLOCKS = ("backbone", "encoder", "decoder")
NOTE = re.compile(r"(\S+), build (\d)\. D4 round (\d{8}-\d{6}),")
MIB = 1 << 20


def f(v, n=4):
    return "eksik" if v is None else f"{v:.{n}f}".replace(".", ",")


def span(x):
    return f"{f(x[0], 3)} [{f(x[1], 3)}–{f(x[2], 3)}]"


def key(member, size, level=3):
    """Round member name of a configuration (fp16, the D2 final tag or a D4 tag) at an input size and builder level."""
    base = {"fp16": "fp16", D2_FINAL: "d2final"}.get(member)
    if base:
        return base + ("-1920" if size == 1920 else "") + (f"-opt{level}" if level != 3 else "")
    return (f"{HI}-" if size == 1920 else "") + member + (f"-opt{level}" if level != 3 else "")


def rounds():
    """round id -> member -> build -> [(model-only, end-to-end) median of every repeat]"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in jsonl("D4.jsonl"):
        m = NOTE.search(r.get("note") or "")
        if m and "_trt-latency_" in r["run_id"] and r["status"] == "valid":
            out[m.group(3)][m.group(1)][int(m.group(2))].append((r["lat_model_median_ms"], r["lat_e2e_median_ms"]))
    return out


def pick_round(needed, round_id):
    data = rounds()
    if round_id is None:
        ok = [k for k, v in data.items() if all(m in v for m in needed)]
        round_id = sorted(ok)[-1] if ok else None
    return round_id, data.get(round_id, {})


def stats(per_build):
    """Median over the builds of each build's median over its repeats, with the smallest and largest build."""
    out = []
    for i in (0, 1):
        x = [median(v[i] for v in reps) for reps in per_build.values()]
        out.append((median(x), min(x), max(x), len(x)))
    return out


def quant_record(tag):
    for name in (f"D4_quantize_{tag}.json", f"D2_kademeli_quantize_{tag}.json"):
        if (RESULTS_DIR / name).exists():
            return json.loads((RESULTS_DIR / name).read_text())
    return None


def accuracy(member, size=640):
    """(TensorRT mAP of build 1, ONNX Runtime mAP) of a configuration at an input size."""
    if member == "fp16":
        if size == 640:
            return next(r["map50_95"] for r in jsonl("D1.jsonl") if r["run_id"] == FP16_MAP_RUN), None
        t = [r for r in jsonl("D2b.jsonl") if f"_fp16_tf32-on-{HI}-autocast-b1_trt-eval_" in r["run_id"] and r["status"] == "valid"]
        return (t[-1]["map50_95"] if t else None), None
    tag = key(member, size).replace("d2final-1920", f"{HI}-{D2_FINAL}").replace("d2final", D2_FINAL)
    if member == D2_FINAL:
        src = ("D2_kademeli.jsonl", "D2_kademeli_ort.jsonl") if size == 640 else ("D2b.jsonl", "D2b_ort.jsonl")
    else:
        src = ("D4.jsonl", "D4_ort.jsonl")
    t = [r for r in jsonl(src[0]) if f"_int8_tf32-on-{tag}-b1_trt-eval_" in r["run_id"] and r["status"] == "valid"]
    o = [r for r in jsonl(src[1]) if r["onnx"].endswith(f"_{tag}.onnx") and r.get("status") != "invalid"]
    return (t[-1]["map50_95"] if t else None), (o[-1]["map50_95"] if o else None)


def engine_pattern(member, size):
    if member == "fp16":
        return r"_fp16_tf32-on-autocast(-wsl2-b\d)?_trt-build" if size == 640 else rf"_fp16_tf32-on-{HI}-autocast-b\d_trt-build"
    return rf"_int8_tf32-on-{HI + '-' if size == 1920 else ''}{re.escape(member)}-b\d_trt-build"


def profile_rows(member, size):
    """Every valid D4 profile row of this configuration's engines at this size (block times are medians over them)."""
    pat = engine_pattern(member, size)
    return [r for r in jsonl("D4_profile.jsonl") if r["status"] == "valid" and re.search(pat, r["engine"])]


def reformats(member, size=640):
    path = RESULTS_DIR / "D4_reformat.json"
    if not path.exists():
        return None
    es = [e for e in json.loads(path.read_text()) if re.search(engine_pattern(member, size), e["engine"])]
    if not es:
        return None
    return (median(len(e["reformats"]) for e in es), median(sum(1 for x in e["reformats"] if x["kind"] != "layout") for e in es),
            median(sum(x["ms"] or 0 for x in e["reformats"]) for e in es))


def main_table(members, round_id):
    needed = [key(m, s) for m in members for s in (640, 1920) if m in ("fp16", D2_FINAL)]
    round_id, lat = pick_round(needed, round_id)
    ref_map = accuracy("fp16")[0]
    ref = {s: stats(lat[key("fp16", s)]) if key("fp16", s) in lat else None for s in (640, 1920)}
    print(f"Latency turu: {round_id or 'yok'} (D4.jsonl, note alanındaki 'D4 round' kimliği)\n")
    print("| Yapılandırma | INT8 node | mAP50-95 640 TensorRT | mAP50-95 640 ONNX Runtime | FP16'ya fark (puan) | "
          "640 model-only (ms) [build aralığı] | 640 FP16'ya göre | 640 kabul | "
          "1920 model-only (ms) [build aralığı] | 1920 FP16'ya göre | 1920 kabul | "
          "640 end-to-end (ms) | 1920 end-to-end (ms) | mAP50-95 1920 (bilgi) | Reformat 640 (quantize/dequantize) | Reformat süresi 640 (ms) |")
    print("|---|" + "---:|" * 15)
    for m in members:
        if m == "fp16":
            name, n = "FP16 referansı", 0
        else:
            rec = quant_record(m)
            name, n = ("D2 final: " if m == D2_FINAL else "") + m, (len(set(rec["nodes_selected_names"])) if rec else None)
        t, o = accuracy(m)
        hi_map = accuracy(m, 1920)[0]
        gap = None if t is None else (t - ref_map) * 100
        cells = {}
        for s in (640, 1920):
            st = stats(lat[key(m, s)]) if key(m, s) in lat else None
            change = (st[0][0] / ref[s][0][0] - 1) * 100 if st and ref[s] and m != "fp16" else None
            if m == "fp16":
                ok = ""
            elif gap is not None and gap < -0.5:
                ok = "hayır: doğruluk (640)"
            elif change is None:
                ok = "latency ölçülmedi"
            else:
                ok = "evet" if change <= -10 else "hayır: hız"
            cells[s] = (span(st[0]) if st else "ölçülmedi", f"%{f(change, 1)}" if change is not None else "", ok,
                        f(st[1][0], 3) if st else "ölçülmedi")
        rf = reformats(m)
        print(f"| {name} | {n if n is not None else 'eksik'} | {f(t)} | {f(o) if o is not None else ('' if m == 'fp16' else 'eksik')} | "
              f"{f(gap, 2)} | {cells[640][0]} | {cells[640][1]} | {cells[640][2]} | {cells[1920][0]} | {cells[1920][1]} | {cells[1920][2]} | "
              f"{cells[640][3]} | {cells[1920][3]} | {f(hi_map) if hi_map is not None else 'ölçülmedi'} | "
              f"{f'{rf[0]:g} ({rf[1]:g})' if rf else 'ölçülmedi'} | {f(rf[2], 3) if rf else 'ölçülmedi'} |")


def blocks_table(members):
    print("| Yapılandırma | Girdi | Backbone (ms) | Encoder (ms) | Decoder (ms) | Toplam (ms) | Profil satırı |\n|---|---|---:|---:|---:|---:|---:|")
    for s in (640, 1920):
        for m in members:
            rows = profile_rows(m, s)
            name = "FP16 referansı" if m == "fp16" else ("D2 final: " if m == D2_FINAL else "") + m
            if not rows:
                print(f"| {name} | {s} | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | 0 |")
                continue
            b = [median(r["block_ms"].get(x, 0) for r in rows) for x in BLOCKS]
            print(f"| {name} | {s} | " + " | ".join(f(v, 3) for v in b) + f" | {f(median(r['total_ms'] for r in rows), 3)} | {len(rows)} |")


def levels_table(members, round_id):
    needed = [key(m, s, l) for m in members for s in (640, 1920) for l in (3, 5)]
    round_id, lat = pick_round(needed, round_id)
    print(f"Latency turu: {round_id or 'yok'}\n")
    print("| Yapılandırma | Girdi | Level | mAP50-95 (build 1) | Model-only (ms) [build aralığı] | End-to-end (ms) | Level 5 − level 3 (model-only) | "
          "Build süresi medyanı (s) | Engine boyutu medyanı (MiB) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    builds = jsonl("D4.jsonl") + jsonl("D1.jsonl") + jsonl("D1b.jsonl") + jsonl("D2_kademeli.jsonl") + jsonl("D2b.jsonl")
    for s in (640, 1920):
        for m in members:
            base = stats(lat[key(m, s)]) if key(m, s) in lat else None
            for level in (3, 5):
                st = stats(lat[key(m, s, level)]) if key(m, s, level) in lat else None
                if m == "fp16":
                    pat = (r"_fp16_tf32-on-autocast(-wsl2-b\d)?_trt-build_" if s == 640 else rf"_fp16_tf32-on-{HI}-autocast-b\d_trt-build_")
                    if level != 3:
                        pat = rf"_fp16_tf32-on-{HI + '-' if s == 1920 else ''}autocast-opt{level}-b\d_trt-build_"
                else:
                    pat = rf"_int8_tf32-on-{HI + '-' if s == 1920 else ''}{re.escape(m)}{f'-opt{level}' if level != 3 else ''}-b\d_trt-build_"
                bt = [r for r in builds if r["status"] == "valid" and r.get("build_time_s") and re.search(pat, r["run_id"])
                      and r["experiment"] in ("D1", "D1b", "D2_kademeli", "D2b", "D4")]
                diff = f"%{f((st[0][0] / base[0][0] - 1) * 100, 1)}" if level != 3 and st and base else ""
                if level == 3:
                    acc = accuracy(m, s)[0]
                else:
                    ev = [r for r in builds if r["status"] == "valid" and r["experiment"] == "D4"
                          and re.search(pat.replace(r"-b\d_trt-build_", "-b1_trt-eval_"), r["run_id"])]
                    acc = ev[-1]["map50_95"] if ev else None
                name = "FP16 referansı" if m == "fp16" else ("D2 final" if m == D2_FINAL else m)
                print(f"| {name} | {s} | {level} | {f(acc) if acc is not None else 'ölçülmedi'} | {span(st[0]) if st else 'ölçülmedi'} | {f(st[1][0], 3) if st else 'ölçülmedi'} | {diff} | "
                      f"{f(median(r['build_time_s'] for r in bt), 0) if bt else 'eksik'} | "
                      f"{f(median(r['engine_size_mb'] for r in bt), 1) if bt else 'eksik'} |")


def size_table():
    rows = {r["name"]: r for r in jsonl("D4_engine_size.jsonl") if r["status"] == "valid"}
    mem = {r["name"]: r for r in jsonl("D4_engine_memory.jsonl") if r["status"] == "valid"}
    print("| Engine | Girdi, batch | Dosya (MiB) | Sıfır blokları ≥64 KiB (MiB, adet) | Ağırlık (MiB) | Sabit (MiB) | Kernel ELF (MiB) | Kalan (MiB) | "
          "Yüklemede GPU belleği (MiB) | Context ile ek bellek (MiB) | device_memory_size_v2 (MiB) |")
    print("|---|---|" + "---:|" * 9)
    for name, r in rows.items():
        g = mem.get(name)
        print(f"| {name} | {r['input']}, {r['batch']} | {f(r['file_bytes'] / MIB, 1)} | {f(r['zero_block_bytes'] / MIB, 1)} ({len(r['zero_blocks'])}) | "
              f"{f(sum(r['weights_bytes'].values()) / MIB, 1)} | {f(sum(r['constants_bytes'].values()) / MIB, 1)} | {f(r['elf_bytes'] / MIB, 1)} | "
              f"{f(r['rest_bytes'] / MIB, 1)} | {f(g['deserialize_bytes'] / MIB, 0) if g else 'ölçülmedi'} | "
              f"{f(g['context_bytes'] / MIB, 0) if g else 'ölçülmedi'} | {f(g['device_memory_size_v2'] / MIB, 1) if g else 'ölçülmedi'} |")
    print("\n| Engine | En büyük sıfır blokları (MiB) |\n|---|---|")
    for name, r in rows.items():
        print(f"| {name} | {', '.join(f(b['bytes'] / MIB, 2) for b in sorted(r['zero_blocks'], key=lambda b: -b['bytes'])[:8])} |")
    for name, r in rows.items():
        if "weight_qdq" in r and "how_weights_are_held" in r["weight_qdq"]:
            w = r["weight_qdq"]
            print(f"\n{name}: ağırlık Q/DQ çifti {w['weight_qdq_pairs']}, " + ", ".join(f"{k}: {v}" for k, v in w["how_weights_are_held"].items())
                  + f", birden fazla layer'da INT8 kopyası: {len(w['weights_held_as_int8_in_several_layers'])}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["main", "blocks", "levels", "size"])
    p.add_argument("--members", nargs="+", default=["fp16", D2_FINAL])
    p.add_argument("--round")
    args = p.parse_args()
    if args.table == "main":
        main_table(args.members, args.round)
    elif args.table == "blocks":
        blocks_table(args.members)
    elif args.table == "levels":
        levels_table(args.members, args.round)
    else:
        size_table()


if __name__ == "__main__":
    main()
