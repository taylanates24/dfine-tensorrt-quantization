# CUDA Graph sütunu: latency.py'ye taşıma ve A/B kontrolü, 17 Aralık 2026

## 1. Özet

D4b'nin CUDA Graph yöntemi (`scripts/d4b_run.py graph`) `scripts/latency.py`'ye ek bir sütun olarak taşındı: TensorRT koşularında model-only'nin yanında graph'lı model-only de ölçülüyor ve `lat_model_graph_median_ms` / `lat_model_graph_p95_ms` alanlarına yazılıyor. Graph'sız model-only ve end-to-end ölçümü değişmedi; aynı oturumda eski ve yeni `latency.py` ile koşulan FP16 A/B'de fark model-only'de -%1,2, end-to-end'de +%0,9 (sınır %1–2), raporlanan bellek (tekrar 1) aynı. Graph ve düz çağrının çıktıları FP16'da ve INT8'de 64 girdinin 64'ünde bayt bayt aynı; branch `feature/latency-cuda-graph` Taylan'ın onayıyla merge'e hazır.

## 2. Sonuç tablosu

`python scripts/graph_report.py` ile `results/latency_cuda_graph.jsonl`'dan üretildi. Hepsi 640×640, batch 1, saat 2505 MHz'e kilitli.

| run_id | latency.py | Engine | Model-only medyan (ms) | Graph'lı model-only medyan (ms) | End-to-end medyan (ms) | Bellek (MB) | Saat kilitten sapan örnek |
|---|---|---|---:|---:|---:|---:|---:|
| `LGab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190449_r1` | master | fp16 | 3,988 | - | 7,019 | 154 | 0/137 |
| `LGab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190449_r2` | master | fp16 | 2,832 | - | 7,058 | 174 | 0/124 |
| `LGab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190449_r3` | master | fp16 | 2,938 | - | 7,053 | 174 | 0/127 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190552_r1` | graph | fp16 | 3,785 | 1,755 | 7,096 | 154 | 0/160 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190552_r2` | graph | fp16 | 2,828 | 1,791 | 7,422 | 432 | 0/151 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190552_r3` | graph | fp16 | 2,829 | 1,797 | 7,207 | 452 | 0/150 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190703_r1` | graph | fp16 | 2,824 | 1,771 | 7,007 | 154 | 0/151 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190703_r2` | graph | fp16 | 2,925 | 1,777 | 7,280 | 432 | 0/151 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190703_r3` | graph | fp16 | 2,846 | 1,806 | 7,085 | 452 | 0/149 |
| `LGab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190812_r1` | master | fp16 | 2,786 | - | 6,650 | 154 | 0/120 |
| `LGab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190812_r2` | master | fp16 | 2,945 | - | 7,005 | 174 | 0/128 |
| `LGab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190812_r3` | master | fp16 | 2,864 | - | 6,985 | 174 | 0/126 |
| `LGab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190914_r1` | master | fp16 | 2,780 | - | 7,040 | 154 | 0/123 |
| `LGab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190914_r2` | master | fp16 | 2,886 | - | 7,065 | 174 | 0/125 |
| `LGab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190914_r3` | master | fp16 | 2,862 | - | 6,999 | 174 | 0/124 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-191015_r1` | graph | fp16 | 2,817 | 1,748 | 6,719 | 154 | 0/147 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-191015_r2` | graph | fp16 | 2,805 | 1,783 | 6,921 | 432 | 0/143 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-191015_r3` | graph | fp16 | 3,840 | 1,768 | 7,084 | 452 | 0/155 |
| `LGab-graph_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-latency_20261217-191125_r1` | graph | int8 | 2,539 | 1,511 | 6,942 | 212 | 0/144 |
| `LGab-graph_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-latency_20261217-191125_r2` | graph | int8 | 2,721 | 1,469 | 6,978 | 490 | 0/145 |
| `LGab-graph_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-latency_20261217-191125_r3` | graph | int8 | 4,022 | 1,444 | 6,737 | 510 | 0/151 |

| FP16, 640, batch 1 | master | graph | Fark |
|---|---:|---:|---:|
| Model-only, tekrarların medyanı (ms) | 2,864 | 2,829 | -1,2 % |
| End-to-end, tekrarların medyanı (ms) | 7,019 | 7,085 | +0,9 % |
| Bellek, tekrar 1'lerin medyanı (MB) | 154 | 154 | +0,0 % |

Graph'lı model-only, tekrarların medyanı: 1,777 ms, aynı koşuların graph'sız model-only'sine göre -37,2 %.

| Koşu grubu | Engine | Byte byte aynı girdi | En büyük fark |
|---|---|---:|---:|
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190552` | fp16 | 64/64 | 0.0 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-190703` | fp16 | 64/64 | 0.0 |
| `LGab-graph_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-191015` | fp16 | 64/64 | 0.0 |
| `LGab-graph_dfine-m_int8_tf32-on-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-latency_20261217-191125` | int8 | 64/64 | 0.0 |

Capture süresi (her koşunun notundan): 64 graph, 0,412–0,489 s.

## 3. Ne yapıldı

- **Branch:** `feature/latency-cuda-graph`, master'dan (`981d27d`, akşam merge'lerinden sonra). Worktree `~/projects/dfine-tq-worktrees/latency-cuda-graph`.
- **`scripts/latency.py`:**
  - `CudaGraphs`: her girdi tensörü için bir `torch.cuda.CUDAGraph`, backend'in stream'inde `execute_async_v3`'ten, `capture_error_mode="global"`. Çağrı, girdinin graph'ını `TrtBackend.__call__` ile aynı stream el sıkışmasıyla oynatıyor. Kopya eklenmiyor; girdi dtype'ı ya da yerleşimi uymazsa script duruyor (aksi hâlde TrtBackend geçici bir kopya bağlar).
  - Graph'lar tekrar 1'in end-to-end fazından sonra yakalanıyor. Böylece tekrar 1'in model-only, bellek ve end-to-end ölçümü graph'sız koşudakiyle aynı sırada ve aynı koşullarda yapılıyor.
  - Her tekrarda end-to-end'den sonra graph'lı model-only ölçülüyor (aynı süreçte, düz ve graph'lı ölçüm tekrarlar boyunca sırayla).
  - Son tekrardan sonra her girdide düz çağrının ve graph'ın çıktısı bayt bayt karşılaştırılıyor; sonuç her satırın notuna yazılıyor.
  - `--graph on|off`, varsayılan `on`, yalnızca TensorRT'de.
  - Timing CSV'lerine `model_graph` fazı da yazılıyor.
- **`scripts/common.py`:** `FIELDS`'a iki alan.
- **`docs/protocol.md`:** Latency bölümüne bir madde, şemaya bir satır, başa değişiklik notu. Precision'lar yine düz model-only medyanıyla karşılaştırılıyor.
- **A/B (`scripts/graph_ab.sh`, `scripts/gpu_run.sh` altında, tek oturum, 19:04–19:12):**
  - Eski: master'ın `latency.py`'si, ayrık bir master checkout'undan (`~/projects/dfine-tq-worktrees/lg-master`, `981d27d`). Yeni: bu branch.
  - D1'in FP16 engine'i (`engines/D1_dfine-m_fp16_tf32-on-autocast_trt-build_20261216-084515.engine`), 3 tur, sıra A B / B A / A B, her koşu 3 tekrar × 1000.
  - Sonra yeni script'le D2'nin son INT8 engine'i (`…encoder-decoder-noattn-nocoord-entropy-n500-b1…223540.engine`) bir kez, INT8'de bayt kontrolü için.
  - Eski script'in timing dosyaları kendi checkout'una yazıldığı için koşu sonunda bu branch'in `results/timings/`'ine kopyalandı.

## 4. Protokolden sapmalar

Bu branch'in kendisi bir protokol değişikliği; Taylan onaylamadan merge edilmeyecek. Ölçüm koşularında sapma yok: bütün tekrarlarda saat kilitten sapan örnek 0.

## 5. Beklenmeyen durumlar

- **Tekrar 2 ve 3'ün belleği:** graph'lı koşularda 432–452 MB (FP16), master'da 174 MB. Graph'lar yüklü kaldığı için bu tekrarlarda onların belleği de sayılıyor. Protokolün raporladığı tekrar 1 değeri iki tarafta aynı (154 MB). Protokol maddesine bir cümleyle yazıldı.
- **Arada bir yavaş tekrar:** düz model-only bazı tekrarlarda yaklaşık 3,8–4,0 ms (master tur 1 r1, graph tur 1 r1, graph tur 3 r3, INT8 r3), diğerlerinde 2,8–2,9 ms. İki script'te de görülüyor ve tekrarların medyanı bundan etkilenmiyor. Graph'lı sütunda böyle bir sıçrama yok (FP16'da 1,748–1,806 ms). Olası neden (çıkarım): düz çağrıdaki CPU tarafı başlatma gecikmesi; graph bunu tek bir çağrıya indiriyor. Doğrulama: `results/timings/` altındaki tek tek süreler.
- **`repo_commit`:** yeni script'in satırlarında `981d27d…-dirty` yazıyor, çünkü koşu commit'ten önce yapıldı. Koşulan `latency.py` bu branch'in ilk commit'indeki dosyayla aynı (bölüm 8).

## 6. Çözülemeyen hatalar

Yok.

## 7. Taylan'ın kararını bekleyen sorular

1. **Merge onayı:** `feature/latency-cuda-graph` master'a merge edilsin mi? Ortak dosyalar (`latency.py`, `common.py`, `protocol.md`) değişiyor. Onaylanırsa master D5 branch'ine merge edilecek ve D5'in latency satırları graph sütununu da verecek.

## 8. Branch ve commit durumu

Branch `feature/latency-cuda-graph`, master'dan açık, merge'e hazır (onay bekliyor). Push yok.

| Commit | Mesaj | Dosyalar |
|---|---|---|
| `f1ff7d7` | `Latency: add model-only with a CUDA Graph as an extra column` | `scripts/latency.py`, `scripts/common.py`, `docs/protocol.md` |
| `b296227` | `Latency: add the A/B check of the CUDA Graph column and its results` | `scripts/graph_ab.sh`, `scripts/graph_report.py`, `results/latency_cuda_graph.jsonl`, `results/timings/LGab*` (42) |
| (bu commit) | `Latency: add the CUDA Graph report` | bu rapor |

Aynı branch'te ayrıca `chore: add the evening merge report of 2026-12-17` → `reports/aksam_merge_2026-12-17.md` (ana ağaç temiz kalsın diye buraya yazıldı).

`~/projects/dfine-tq-worktrees/lg-master` yalnızca A/B'nin eski tarafı içindi (ayrık master checkout'u); rapordan sonra kaldırılacak.

## 9. Sonraki faz için öneri

Onaylanırsa: master'a `--no-ff` merge, branch silinir, master D5 branch'ine merge edilir. D5'in latency satırları graph sütununu otomatik verir (`--graph on` varsayılan).
