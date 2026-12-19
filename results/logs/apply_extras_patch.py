# applies the diagnostic configurations and the profile step to scripts/fp8_mix.py and scripts/fp8_run.py
import re
p='scripts/fp8_mix.py'
s=open(p).read()
s=s.replace('''CONFIGS = ("fp8-full", "fp8-full-coord", "fp8-fp16", "fp8-int8", "fp8-int8-fp16")''','''CONFIGS = ("fp8-full", "fp8-full-coord", "fp8-fp16", "fp8-int8", "fp8-int8-fp16", "fp8-bb", "fp8-attn")''')
s=s.replace('''  fp8-int8-fp16    FP8: ATT; INT8: the 150 nodes of D2 final
''','''  fp8-int8-fp16    FP8: ATT; INT8: the 150 nodes of D2 final
  fp8-bb           diagnosis: fp8-full without FP8 attention MatMuls (backbone, encoder, decoder FP8, ATT and COORD FP16)
  fp8-attn         diagnosis: fp8-fp16 with FP8 attention MatMuls (encoder, decoder, ATT FP8, backbone and COORD FP16)
''')
s=s.replace('''    if config == "fp8-int8":''','''    if config == "fp8-bb":
        return {n for n in nocoord if not match(n, [ATT])}, set()
    if config == "fp8-attn":
        return {n for n in nocoord if not match(n, [BB])}, set()
    if config == "fp8-int8":''')
open(p,'w').write(s)
p='scripts/fp8_run.py'
s=open(p).read()
s=s.replace('''PRECISION = {''','''EXTRA = ("fp8-bb", "fp8-attn")  # diagnosis configurations, one build each, accuracy only
PRECISION = {"fp8-bb": "fp8", "fp8-attn": "fp8", ''')
s=s.replace('''    if args.step in ("build", "ort") and args.config not in CONFIGS:
        p.error(f"--config is one of {CONFIGS}")''','''    if args.step in ("build", "ort") and args.config not in CONFIGS + EXTRA:
        p.error(f"--config is one of {CONFIGS + EXTRA}")''')
s=s.replace('''def latency_engine(args):''','''def profile(args):
    """Per-layer times (IProfiler, 200 runs, locked clock) summed per block and precision, results/FP8_profile.jsonl."""
    from d2_kademeli import profile_engines

    profile_engines(args.engines, 200, out=f"{EXPERIMENT}_profile.jsonl")


def latency_engine(args):''',1)
s=s.replace('''"graph": graph, "check": check, "round": round_}''','''"graph": graph, "check": check, "round": round_, "profile": profile}''')
s=s.replace('''    p.add_argument("--engine")
''','''    p.add_argument("--engine")
    p.add_argument("--engines", nargs="*", default=[])
''')
open(p,'w').write(s)
print("patched")
