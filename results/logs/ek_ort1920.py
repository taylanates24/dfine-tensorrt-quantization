"""ORT mAP at 1920x1088: d2_diag.py with the 1920 pre-processing (as d4_run.use_1920_preprocess). Usage: ek_ort1920.py <onnx> <label> <out.jsonl>"""
import sys
sys.path.insert(0, "scripts")
import eval_coco, d4_run, d2_diag
d4_run.use_1920_preprocess(eval_coco)
onnx, label, out = sys.argv[1:4]
sys.argv = ["d2_diag.py", onnx, "--backend", "ort", "--label", label, "--out", out]
d2_diag.main()
