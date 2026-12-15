"""One-off: move the D0 rows to the schema of the D0 closing step. No measured value changes.

- Adds tf32 (empty) and eval_batch.
- Accuracy rows: the batch value moves to eval_batch. Latency rows keep batch.
- Adds to the note how a run was taken, as the project owner asked.
Running it twice changes nothing.
"""

import json

from common import FIELDS, RESULTS_DIR

TEMP_LIB = "geçici LD_LIBRARY_PATH ayarıyla alındı"
NO_CLOCK = "saat kaydı olmadan alındı"
# Not recorded at run time. No script or D-FINE code sets them, so these are the defaults of the pinned torch.
TF32 = "cuda.matmul.allow_tf32=False, float32_matmul_precision=highest"
CUDNN = "cudnn.allow_tf32=True"
NOTES = {
    "D0_dfine-m_fp32_repo-eval_20261216-000148": [TEMP_LIB, CUDNN, TF32],
    "D0_dfine-m_fp32_torch-eval_20261216-000638": [TEMP_LIB, CUDNN, TF32],
    "D0_dfine-m_fp32_torch-latency_20261216-001758_r1": [NO_CLOCK, TF32],
    "D0_dfine-m_fp32_torch-latency_20261216-001758_r2": [NO_CLOCK, TF32],
    "D0_dfine-m_fp32_torch-latency_20261216-001758_r3": [NO_CLOCK, TF32],
}


def main():
    path = RESULTS_DIR / "D0.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if "eval_batch" not in row and "-eval_" in row["run_id"]:
            row["eval_batch"], row["batch"] = row["batch"], None
        for text in NOTES.get(row["run_id"], []):
            if text not in row["note"]:
                row["note"] += f" [{text}]"
    path.write_text("".join(json.dumps({k: r.get(k) for k in FIELDS}, ensure_ascii=False) + "\n" for r in rows))

    for name in ("memory_methods_D0_run1.json", "memory_methods_D0_20261216-000837.json"):
        path = RESULTS_DIR / name
        path.write_text(json.dumps({"note": TEMP_LIB, **json.loads(path.read_text())}, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
