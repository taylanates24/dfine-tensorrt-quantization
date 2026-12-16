# D1 güncelleme raporu

Tarih: 2026-12-16, 10:50 · Branch: `feature/d1-trt-fp16` · Ayrıntılı rapor: `reports/D1_2026-12-16.md`

## 1. Durum

- **Biten:** ONNX export, TensorRT FP32 (TF32 kapalı ve açık), FP16 (AutoCast) ve bunların kilitli saatteki (core 2505 MHz) doğruluk, latency ve bellek ölçümleri.
- **Bugün eklenen:** paralel ajanlar için GPU kilidi ve CLAUDE.md'deki "Paralel çalışma" bölümü.
- **Bekleyen:** varsayılan saat ölçümü, 7 commit ve merge. Hafta içi 19:00'a kadar commit atılamıyor.

## 2. Ana sonuçlar (kilitli saat)

FP16 (gerçek görüntü), TF32 kapalı FP32'ye göre model-only 1,66 kat, end-to-end 1,15 kat hızlı. mAP50-95 kaybı 0,047 puan: 0,02 puanlık gürültü tabanının üzerinde, ama küçük.

Tablolar `scripts/report_d1.py` ile `results/D1.jsonl` ve `results/D0.jsonl`'dan üretildi, D1 raporundan aynen alındı. mAP 0–1 aralığında. Latency üç tekrarın medyanı, GPU belleği 1. tekrarın değeri.

| Yapılandırma | mAP50-95 | mAP50 | AP small | AP medium | AP large | Model medyan (ms) | Model p95 (ms) | E2E medyan (ms) | E2E p95 (ms) | Throughput (görüntü/s) | GPU bellek (MiB) | Engine (MiB) | Build (s) | Layer precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 0.5229 | 0.6986 | 0.3320 | 0.5652 | 0.7016 | 16.49 | 32.45 | 21.70 | 25.56 | 51.7 | 234 |  |  |  |
| TensorRT FP32, TF32 kapalı | 0.5228 | 0.6986 | 0.3320 | 0.5652 | 0.7014 | 4.78 | 4.92 | 8.37 | 10.50 | 208.7 | 274 | 174.9 | 62.0 | Float 389 |
| TensorRT FP32, TF32 açık | 0.5228 | 0.6985 | 0.3319 | 0.5652 | 0.7013 | 4.36 | 4.57 | 8.31 | 10.89 | 228.1 | 272 | 172.4 | 64.2 | Float 405 |
| TensorRT FP16 (AutoCast, gerçek görüntü) | 0.5223 | 0.6984 | 0.3319 | 0.5644 | 0.7020 | 2.87 | 3.97 | 7.24 | 10.27 | 337.0 | 154 | 67.4 | 111.0 | Half 310, Float+Half 19, Float 2 |
| TensorRT FP16 (autocast_random) | 0.5225 | 0.6987 | 0.3310 | 0.5651 | 0.7022 | 2.76 | 4.17 | 7.01 | 10.42 | 340.2 | 154 | 66.8 | 106.0 | Half 297, Float+Half 16, Float 1 |

**Hızlanma (taban: TensorRT FP32, TF32 kapalı)**

| Yapılandırma | Model-only | End-to-end | E2E − model medyanı (ms) |
|---|---:|---:|---:|
| PyTorch FP32 | 0.29× | 0.39× | 5.21 |
| TensorRT FP32, TF32 kapalı | 1.00× | 1.00× | 3.59 |
| TensorRT FP32, TF32 açık | 1.09× | 1.01× | 3.95 |
| TensorRT FP16 (AutoCast, gerçek görüntü) | 1.66× | 1.15× | 4.37 |
| TensorRT FP16 (autocast_random) | 1.73× | 1.19× | 4.25 |

**mAP50-95 farkı**

| Yapılandırma | Fark (puan) | 0.02 puanlık gürültü tabanının altında mı? | Doğruluk run_id |
|---|---:|---:|---:|
| PyTorch FP32 | +0.008 | evet | `D0_dfine-m_fp32_torch-eval_20261216-004815` |
| TensorRT FP32, TF32 kapalı | taban |  | `D1_dfine-m_fp32_tf32-off_trt-eval_20261216-084835` |
| TensorRT FP32, TF32 açık | -0.001 | evet | `D1_dfine-m_fp32_tf32-on_trt-eval_20261216-085006` |
| TensorRT FP16 (AutoCast, gerçek görüntü) | -0.047 | hayır | `D1_dfine-m_fp16_tf32-on-autocast_trt-eval_20261216-085134` |
| TensorRT FP16 (autocast_random) | -0.033 | hayır | `D1_dfine-m_fp16_tf32-on-autocast-random_trt-eval_20261216-085259` |

- **TF32:** model-only yaklaşık %9 kazandırıyor, doğruluğu ölçülebilir biçimde değiştirmiyor.
- **End-to-end:** FP16'da ön ve son işleme ile kopyalar engine'den uzun sürüyor, toplam hızlanmayı bu sınırlıyor.
- **AutoCast girdisi:** gerçek ve rastgele girdiyle üretilen FP16 engine'lerin mAP farkı gürültü tabanının altında.

## 3. Alınan kararlar

| Konu | Karar |
|---|---|
| GPU belleği | Yalnızca 1. tekrarın değeri raporlanır |
| FP16 referansı | Gerçek görüntülü AutoCast (128 train2017 görüntüsü, seed 0) |
| Build sayısı (D2'den itibaren) | Yapılandırma başına 3 build. Latency üçünde, mAP ilkinde, final yapılandırmalarda üçünde |

## 4. GPU kilidi ve paralel çalışma

- `scripts/gpu_run.sh <komut>`, komutu ortak `.gpu.lock` kilidini tutarak çalıştırıyor. Dosya `.gitignore`'da.
- CLAUDE.md'ye "Paralel çalışma" bölümü ve Kural 4'ün ek cümlesi girdi.

| Test | Sonuç |
|---|---|
| D2 ajanı kilidi tutarken `flock -n` | başarısız (çıkış 1), beklenen |
| `gpu_run.sh` kilidi tutarken ikinci `flock -n`, iki kez | ikisi de başarısız (çıkış 1), beklenen |
| `gpu_run.sh` bittikten sonra `flock -n` | başarılı (çıkış 0), kilit bırakılmış |

- `.gpu.lock` silinmemeli, çünkü yeniden oluşturulan dosya ayrı bir kilit olur. `gpu_run.sh` kendi içinden çağrılmamalı, sonsuza kadar bekler.
- D1'in ölçümleri bu kilitten önce alındı. O sırada yalnızca script'lerdeki "GPU meşgul mü" kontrolü vardı.

## 5. Açıklanamayan durumlar

- **PyTorch latency'si** kilitli saatte de sıçrıyor. 2. ve 3. tekrarda p95, medyanın yaklaşık iki katı.
- **FP16'da p95** medyandan belirgin biçimde uzak, FP32 engine'lerde bu neredeyse yok.
- **FP32 engine'in belleği** ilk çıkarımlardan sonra torch dışında yaklaşık 40 MiB büyüyor.

Ölçümler ve olası nedenler D1 raporunun 5. bölümünde.

## 6. Bekleyen işler

1. **Varsayılan saat ölçümü.** 09:27–09:28 kontrolünde core saati boşta 2505 MHz'ti, yani hâlâ kilitliydi. Bu yüzden ölçülmedi. Windows'ta kilit kaldırılınca PyTorch FP32, TRT FP32 TF32 off, TRT FP32 TF32 on ve FP16 (gerçek görüntü) 3 tekrarla ölçülecek ve "Engine hızlandıkça saat daha mı çok düşüyor?" sorusu cevaplanacak.
2. **Commit'ler.** 19:00'dan sonra sırayla, dosyalar tek tek adıyla verilerek atılacak:

| # | Mesaj | Dosyalar |
|---|---|---|
| 1 | `D1: add clock mode, timing records and the memory, FP16 and build rules to the protocol` | `docs/protocol.md`, `scripts/common.py`, `scripts/pipeline.py`, `scripts/eval_coco.py`, `scripts/latency.py`, `scripts/gpu_clock.py`, `scripts/clock_probe.py`, `scripts/recording_check.py`, `scripts/memory_growth.py`, `scripts/make_table.py` |
| 2 | `D1: add ONNX export, fixed-seed image selection and output comparison` | `scripts/export_onnx.py`, `scripts/selection.py`, `scripts/compare_outputs.py`, `results/onnx_export_D1.json`, `results/image_lists/train2017_seed0_n128.json` |
| 3 | `D1: add TensorRT build script and fix the layer precision summary` | `scripts/build_trt.py`, `scripts/layer_precision.py`, `docs/trt_notes.md` |
| 4 | `D1: add AutoCast FP16 conversion and node list comparison` | `scripts/autocast_fp16.py`, `scripts/autocast_compare.py`, `results/autocast_*.json` |
| 5 | `D1: add accuracy, locked-clock latency and layer dumps` | `results/D1.jsonl`, `results/layers/D1_*`, `results/timings/D1_*`, `results/timings/clock_probe_D1*`, `results/compare_D1_*.json`, `results/clock_probe_*.json`, `results/recording_check_*.json`, `results/memory_growth_*.json` |
| 6 | `D1: add GPU lock wrapper for parallel agents` | `scripts/gpu_run.sh`, `.gitignore` |
| 7 | `D1: add report and table script` | `scripts/report_d1.py`, `reports/D1_2026-12-16.md`, `reports/D1_guncelleme_2026-12-16.md` |

3. **Merge.** "merge'le" denince önce `feature/d0-setup`, `master`'a `--no-ff` ile merge edilecek, sonra D1 commit'leri atılacak.
4. **D1b.** Yeni oturumda, yeni prompt'la başlayacak.
