# applied to scripts/ek_report.py by results/logs/apply_report_patch.py
STEP2 = '''

def find_round(size, batch):
    """Newest valid round with all three members of a size and batch (3 builds each)."""
    seen = defaultdict(lambda: defaultdict(set))
    for r in jsonl("EK.jsonl"):
        m = re.search(rf"(fp16|int8|fp8)-{size}-bs{batch}, build (\\d)\\. EK batch round (\\d{{8}}-\\d{{6}})", r.get("note") or "")
        if m and "_trt-latency_" in r["run_id"] and r["status"] == "valid":
            seen[m.group(3)][m.group(1)].add(int(m.group(2)))
    ok = [k for k, v in seen.items() if len(v) == 3 and all(len(b) == 3 for b in v.values())]
    return max(ok) if ok else None


def step2(size, batch):
    rid = find_round(size, batch)
    if not rid:
        print(f"{size}x batch {batch}: tamamlanmış tur yok (ölçülemedi)\\n")
        return None
    lat = latency(rid, batch)
    names = [(c, f"{c}-{size}-bs{batch}") for c in ("fp16", "int8", "fp8")]
    label = {"fp16": "FP16 (AutoCast)", "int8": "INT8 D2 final", "fp8": "fp8-fp16"}
    st = {c: (stats(lat[n]["plain"]), stats(lat[n]["graph"])) for c, n in names}
    print(f"Girdi {size}{'' if size == 640 else 'x1088'}, batch {batch}, tur {rid}. Süreler kare başına (batch süresi / {batch}).\\n")
    print("| Yapılandırma | Kare başına model-only (ms) [build aralığı] | Kare başına graph'lı (ms) [build aralığı] | Batch süresi, graph'lı (ms) | Model-only, FP16'ya göre | "
          "Graph'lı, FP16'ya göre | Model-only, INT8'e göre | Graph'lı, INT8'e göre |\\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for c, n in names:
        p, g = st[c]
        print(f"| {label[c]} | {span(p)} | {span(g)} | {f(g[0] * batch if g else None)} | {'' if c == 'fp16' else pct(p, st['fp16'][0])} | {'' if c == 'fp16' else pct(g, st['fp16'][1])} | "
              f"{'' if c == 'int8' else pct(p, st['int8'][0])} | {'' if c == 'int8' else pct(g, st['int8'][1])} |")
    print()
    return rid, st


def trend():
    """fp8-fp16 against FP16 and INT8 for every size and batch: batch 1 comes from the FP8 phase's rounds (reports/FP8_2026-12-20.md)."""
    print("| Girdi | Batch | fp8-fp16 / FP16, model-only | fp8-fp16 / FP16, graph'lı | fp8-fp16 / INT8, model-only | fp8-fp16 / INT8, graph'lı | Kare başına FP16, graph'lı (ms) | Kare başına fp8-fp16, graph'lı (ms) | Kare başına INT8, graph'lı (ms) |\\n"
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for size in (640, 1920):
        for batch in (4, 8):
            rid = find_round(size, batch)
            if not rid:
                print(f"| {size} | {batch} | ölçülemedi | | | | | | |")
                continue
            lat = latency(rid, batch)
            s = {c: (stats(lat[f"{c}-{size}-bs{batch}"]["plain"]), stats(lat[f"{c}-{size}-bs{batch}"]["graph"])) for c in ("fp16", "int8", "fp8")}
            print(f"| {size} | {batch} | {pct(s['fp8'][0], s['fp16'][0])} | {pct(s['fp8'][1], s['fp16'][1])} | {pct(s['fp8'][0], s['int8'][0])} | {pct(s['fp8'][1], s['int8'][1])} | "
                  f"{f(s['fp16'][1][0])} | {f(s['fp8'][1][0])} | {f(s['int8'][1][0])} |")


def batchcheck():
    print("| Girdi | Batch | Yapılandırma | Batch 1 engine'inin tespiti (skor ≥ 0,5) | Batch N'de bulunan | Batch N'de yeni | Batch 1'in 2. build'inde bulunan | Orada yeni |\\n|---|---:|---|---:|---:|---:|---:|---:|")
    for r in jsonl("EK_batch_check.jsonl"):
        if r["status"] != "valid":
            continue
        a, b = r["batchN_against_batch1"], r["batch1_build2_against_batch1"]
        print(f"| {r['size']} | {r['batch']} | {r['config']} | {a['detections_reference']} | {a['found_again']} | {a['new_detections']} | {b['found_again']} | {b['new_detections']} |")
'''
