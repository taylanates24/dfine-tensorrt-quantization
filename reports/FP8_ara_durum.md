# FP8 ara durum: 640 doğruluğu (20 Aralık'a kalan geceden, 19 Aralık 2026 21:58)

Kısa ara not. Final rapor `reports/FP8_2026-12-20.md`. Tüm sayılar `scripts/fp8_report.py` ile `results/` dosyalarından üretildi.

## Doğruluk, 640×640, COCO val2017'nin tamamı (5000 görüntü), TensorRT 11.5.0.63

| Yapılandırma | Q/DQ'lu node (FP8 / INT8) | TensorRT mAP50-95 (build 1) | FP16'ya göre (puan) | INT8 D2 final'a göre (puan) | ONNX Runtime mAP50-95 | TensorRT − ONNX Runtime (puan) | TensorRT run_id | ONNX Runtime kaydı |
|---|---:|---:|---:|---:|---:|---:|---|---|
| FP16 (AutoCast) | 0 / 0 | 0,5223 |  | 0,24 | – | – | `FP8_dfine-m_fp16_tf32-on-autocast_trt-eval_20261219-211206` | – |
| INT8 D2 final | 0 / 150 | 0,5199 | -0,24 |  | – | – | `FP8_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-eval_20261219-211329` | – |
| fp8-full | 187 / 0 | 0,5127 | -0,96 | -0,72 | 0,5129 | -0,02 | `FP8_dfine-m_fp8_tf32-on-fp8-full-b1_trt-eval_20261219-210754` | `engines/FP8_onnx/dfine-m_fp8-full.onnx` |
| fp8-full-coord | 215 / 0 | 0,3771 | -14,52 | -14,28 | 0,3771 | -0,00 | `FP8_dfine-m_fp8_tf32-on-fp8-full-coord-b1_trt-eval_20261219-210917` | `engines/FP8_onnx/dfine-m_fp8-full-coord.onnx` |
| fp8-fp16 | 137 / 0 | 0,5207 | -0,16 | 0,08 | 0,5216 | -0,09 | `FP8_dfine-m_fp8_tf32-on-fp8-fp16-b1_trt-eval_20261219-211042` | `engines/FP8_onnx/dfine-m_fp8-fp16.onnx` |
| fp8-int8 | 50 / 150 | engine yok | – | – | 0,5120 | – | – | `engines/FP8_onnx/dfine-m_fp8-int8.onnx` |
| fp8-int8-fp16 | 10 / 150 | engine yok | – | – | 0,5197 | – | – | `engines/FP8_onnx/dfine-m_fp8-int8-fp16.onnx` |

- **fp8-int8 ve fp8-int8-fp16 için engine yok.** TensorRT hem 11.5.0.63'te hem 10.16.1.11'de FP8 ve INT8'i aynı ağda reddediyor: "INT8 and FP8 mixed precision is allowed only when building network with kSTRONGLY_TYPED mode on Blackwell+ platforms" (RTX 4080 Ada, sm89). Ayrıntı ve komutlar: `results/FP8_build_failures.json`. Bu iki satırdaki ONNX Runtime sayısı yalnızca Q/DQ modelinin simülasyonudur, TensorRT'de bir engine'in sonucu değildir.
- **FP8 calibration: max.** ModelOpt 0.49.0'ın `quantize_mode=fp8` için kod varsayılanı `entropy`, `max` değil; ama FP8 akışı INT8 calibration yapıp scale'leri 448/127 ile çeviriyor ve `int8_to_fp8` docstring'i bunun yalnızca max calibration'lı modellerde geçerli olduğunu söylüyor. Bu yüzden `max` verildi. INT8 kısımlarda entropy (D2 final'ın scale'leri).
- **TensorRT ile ONNX Runtime uyuşuyor** (fark en çok 0,09 puan), yani FP8 attention'da D2'deki fused MHA hatasının kalıbı görünmüyor: `fp8-full`'da fused `_gemm_mha_v2` layer'ları FP8 girdi ve çıktıyla çalışıyor ve mAP ONNX Runtime ile aynı.
- **Koordinat aritmetiği FP8 olunca doğruluk çöküyor** (`fp8-full-coord` 14,5 puan kayıp); TensorRT ve ONNX Runtime aynı sayıyı veriyor, yani nedeni quantization'ın kendisi.

## Layer precision (build 1)

| Yapılandırma | Layer (toplam) | Tensor tipine göre (protokolün layer_precision_summary'si) | Hesap layer'ı: FP8 | INT8 | FP16 | FP32 | Fused MHA layer'ı: girdi → çıktı | FP8 niyetli, FP8 kernel'e düşmeyen Conv/MatMul/Gemm | build run_id |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| fp8-full | 465 | FP8+Half 232, sync 96, Half 95, FP8 37, Float+Half 5 | 146 | 0 | 38 | 0 | FP8 → FP8 | decoder/decoder/dec_score_head.3/MatMul → Half | `FP8_dfine-m_fp8_tf32-on-fp8-full-b1_trt-build_20261219-210628` |
| fp8-full-coord | 465 | FP8+Half 232, sync 96, Half 95, FP8 37, Float+Half 5 | 146 | 0 | 38 | 0 | FP8 → FP8 | decoder/decoder/dec_score_head.3/MatMul → Half | `FP8_dfine-m_fp8_tf32-on-fp8-full-coord-b1_trt-build_20261219-205956` |
| fp8-fp16 | 457 | Half 173, FP8+Half 171, sync 84, FP8 22, Float+Half 5, noop 2 | 108 | 0 | 76 | 0 | Half → FP8 | decoder/decoder/dec_score_head.3/MatMul → Half | `FP8_dfine-m_fp8_tf32-on-fp8-fp16-b1_trt-build_20261219-210151` |
| fp16 | 427 | Half 310, sync 51, noop 45, Float+Half 19, Float 2 | 0 | 0 | 180 | 1 | Half → Half | yok | `D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515` |
| int8-d2final | 417 | Half 147, Int8 102, Half+Int8 67, sync 49, noop 25, Float+Int8 12, Float+Half+Int8 8, Float+Half 7 | 0 | 121 | 71 | 0 | Half → Int8 | yok | `D2_kademeli_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-build_20261216-223540` |

## 640 hız, aynı turda, kilitli 2505 MHz, batch 1, 3 build

Tur: 20261219-213603, girdi 640

| Yapılandırma | Model-only (ms) [build aralığı] | Graph'lı model-only (ms) [build aralığı] | End-to-end (ms) [build aralığı] | Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Model-only, INT8 D2 final'a göre | Graph'lı, INT8 D2 final'a göre | GPU belleği (MiB) [build aralığı] | Engine (MiB) [build aralığı] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 (AutoCast) | 2,825 [2,818–2,851] | 1,750 [1,689–1,813] | 7,353 [6,973–7,435] |  |  | %7,1 | %20,2 | 154 [154–154] | 67,0 [66,8–67,4] |
| INT8 D2 final | 2,637 [2,621–2,699] | 1,455 [1,438–1,463] | 7,166 [7,152–7,442] | %-6,6 | %-16,8 |  |  | 212 [212–212] | 126,0 [125,8–126,2] |
| fp8-full | 2,895 [2,870–2,915] | 1,559 [1,554–1,584] | 7,401 [7,060–7,417] | %2,5 | %-10,9 | %9,8 | %7,1 | 156 [156–156] | 61,1 [61,0–61,1] |
| fp8-full-coord | 2,876 [2,839–2,885] | 1,558 [1,549–1,589] | 7,290 [7,289–7,510] | %1,8 | %-11,0 | %9,1 | %7,0 | 156 [156–156] | 61,1 [61,1–61,1] |
| fp8-fp16 | 2,926 [2,875–2,993] | 1,574 [1,564–1,628] | 7,482 [7,450–7,582] | %3,6 | %-10,1 | %11,0 | %8,1 | 158 [158–158] | 66,6 [66,4–66,7] |

latency.py tekrarı: 45, kilitten sapan saat örneği olan: 0. Graph ölçümü tekrarı: 90, kilitten sapan saat örneği olan: 0.

Durum: 640 doğruluğu ve 640 hız turu bitti, 1920 hazırlığı (FP8 calibration, 3 engine × 3 build) sürüyor. Bu not commit'lendi; rapor yazılana kadar sayılar bu dosyadaki tablolardan değil `results/`tan alınır.
