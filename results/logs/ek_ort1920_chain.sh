#!/usr/bin/env bash
cd ~/projects/dfine-tq-worktrees/ek-olcumler
P=~/projects/dfine-tensorrt-quantization/.condaenv/bin/python
for f in high typical; do
  $P results/logs/ek_ort1920.py engines/D2_onnx/dfine-m_int8_f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-first-$f.onnx "onnxruntime first-$f 1920" results/EK_d2c1920_ort.jsonl > results/logs/ek3b_ort1920_$f.log 2>&1 || echo "FAILED $f"
done
echo done
