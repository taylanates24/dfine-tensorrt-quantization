# Ek ölçümler, ara durum

## Adım 1: diag varyantının (`diag-pan-decoder`) hızı, 1920×1088, batch 1 — BİTTİ

Varyant: F1920c'nin tanı varyantı. INT8 yalnızca encoder'ın ikinci yarısında (PAN) ve decoder'da, encoder'ın ilk yarısı, backbone, attention MatMul'ları ve koordinat aritmetiği FP16. Üç build (`EK_..._diag-pan-decoder-b1/b2/b3`), D2yan yöntemi: batch 1, model-only, CUDA Graph'lı ve graph'sız, 4 üye aynı turda dönüşümlü, saat 2505 MHz'e kilitli, kilitten sapan saat örneği yok (72 graph tekrarı ve 36 latency tekrarı), graph ile graph'sız çıktı 64 girdide bayt bayt aynı. mAP değerleri önceki fazların satırlarından (build 1).

Tur: 20261220-133753

| Yapılandırma | mAP50-95 1920 | FP16'ya göre kayıp (puan) | Model-only (ms) [build aralığı] | Graph'lı model-only (ms) [build aralığı] | Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Graph'lı, INT8 D2 final'a göre | Model-only: INT8'in kazancının korunan payı | Graph'lı: korunan pay | mAP run_id |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fp16 | 0,5142 | – | 6,301 [6,263–6,343] | 5,207 [5,107–5,368] |  |  | %37,2 |  |  | `F1920c_dfine-m_fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-eval_20261219-020655` |
| int8-d2final | 0,5041 | 1,01 | 4,928 [4,921–4,985] | 3,796 [3,776–3,798] | %-21,8 | %-27,1 |  |  |  | `F1920c_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-eval_20261219-020906` |
| fp8-fp16 | 0,5131 | 0,11 | 5,319 [5,123–5,339] | 4,395 [4,358–4,418] | %-15,6 | %-15,6 | %15,8 | %71,5 | %57,6 | `FP8_dfine-m_fp8_tf32-on-f1920-1920x1088-fp8-fp16-b1_trt-eval_20261219-221127` |
| diag-pan-decoder | 0,5124 | 0,19 | 5,503 [5,397–5,521] | 4,335 [4,285–4,336] | %-12,7 | %-16,8 | %14,2 | %58,1 | %61,8 | `F1920c_diag_dfine-m_int8_tf32-on-f1920-1920x1088-diag-pan-decoder-b1_trt-eval_20261219-023010` |

Tur `20261220-133753`. Satırlar: `results/EK.jsonl` (latency.py), `results/EK_graph.jsonl` (graph'lı ve graph'sız), graph kontrolü `results/EK_graph_check.jsonl`.

**Okuma.** Diag varyantı INT8 D2 final'ın kazancının model-only'de %58'ini, graph'lıda %62'sini koruyor. fp8-fp16'ya göre graph'sız yavaş (5,503 ms ve 5,319 ms), graph'lı hızlı (4,335 ms ve 4,395 ms, build aralıkları çakışmıyor: 4,285–4,336 ve 4,358–4,418). Doğruluk: 0,19 puan kayıp, fp8-fp16 0,11. Yani graph'lıda fark %1,4, graph'sızda ters yönde %3,5; ikisi de INT8 D2 final'ın (3,796 ms graph'lı) gerisinde.
