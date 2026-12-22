# Ek ölçümler, 22 Aralık 2026

Bu rapor `feature/ek-olcumler` branch'indeki bütün adımları kapatır. Tablolar `scripts/ek_report.py` ve `scripts/ek_report_d2c.py` ile `results/`'tan üretildi. 20 Aralık'taki yarım rapor: `reports/ek_olcumler_2026-12-20.md` (bu rapor onun yerine geçer).

## 1. Özet

Dört adımın hepsi bitti ve yarım kalan ölçüm yok; yalnızca 3b'de "high" ve "typical" için build 2 ve 3 koşulmadı. Ana sonuçlar: (1) 1920'de diag varyantı INT8 D2 final'ın kazancının model-only'de %58'ini, graph'lıda %62'sini koruyor, fp8-fp16'dan graph'lıda hızlı, graph'sızda yavaş; (2) FP8'in FP16'ya göre kare başına graph'lı kazancı batch büyüdükçe küçülüyor: 640'ta %10,1 (batch 1), %4,4 (4), %1,3 (8); 1920'de %15,6 (1), %7,0 (4), %1,7 (8); INT8 D2 final'ınki ise 640'ta %16,8, %14,0, %17,8 ve 1920'de %27,1, %28,8, %26,6 ile korunuyor; (3a) D2c'deki 640 kaybı büyük ölçüde encoder'a giren üç backbone çıkışının (input_proj girdileri) scale'inden geliyor: yalnızca onları "typical" modelinkilerle değiştirmek TensorRT'de 0,5124'ü 0,5211'e çıkarıyor; (3b) 1920'de ilk görüntü INT8 D2 final'ı çok duyarlı kılıyor: "typical" 0,4465, "high" 0,3266 (F1920c'nin ilk görüntüsü 0,5041); ONNX Runtime iki sonucu da 0,002 puan içinde doğruladı. Branch merge'e hazır, Taylan'ın onayı bekleniyor.

## 2. Sonuç tabloları

### 2.1 Adım 1: diag varyantının hızı, 1920×1088, batch 1

Tur `20261220-133753`, 3 build, saat 2505 MHz kilitli, 4 üye dönüşümlü, kilitten sapan saat örneği yok, graph'lı ve graph'sız çıktı 64 girdide bayt bayt aynı. Satırlar: `results/EK.jsonl`, `results/EK_graph.jsonl`, `results/EK_graph_check.jsonl`.

| Yapılandırma | mAP50-95 1920 | FP16'ya göre kayıp (puan) | Model-only (ms) [build aralığı] | Graph'lı model-only (ms) [build aralığı] | Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Graph'lı, INT8 D2 final'a göre | Model-only: INT8'in kazancının korunan payı | Graph'lı: korunan pay | mAP run_id |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fp16 | 0,5142 | – | 6,301 [6,263–6,343] | 5,207 [5,107–5,368] |  |  | %37,2 |  |  | `F1920c_dfine-m_fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-eval_20261219-020655` |
| int8-d2final | 0,5041 | 1,01 | 4,928 [4,921–4,985] | 3,796 [3,776–3,798] | %-21,8 | %-27,1 |  |  |  | `F1920c_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-eval_20261219-020906` |
| fp8-fp16 | 0,5131 | 0,11 | 5,319 [5,123–5,339] | 4,395 [4,358–4,418] | %-15,6 | %-15,6 | %15,8 | %71,5 | %57,6 | `FP8_dfine-m_fp8_tf32-on-f1920-1920x1088-fp8-fp16-b1_trt-eval_20261219-221127` |
| diag-pan-decoder | 0,5124 | 0,19 | 5,503 [5,397–5,521] | 4,335 [4,285–4,336] | %-12,7 | %-16,8 | %14,2 | %58,1 | %61,8 | `F1920c_diag_dfine-m_int8_tf32-on-f1920-1920x1088-diag-pan-decoder-b1_trt-eval_20261219-023010` |

**Cevap (ölçüm):** diag varyantı INT8 D2 final'ın kazancının model-only'de %58,1'ini, graph'lıda %61,8'ini koruyor (fp8-fp16: %71,5 ve %57,6). fp8-fp16'dan graph'lıda hızlı (4,335 ms ve 4,395 ms, build aralıkları çakışmıyor), graph'sızda yavaş (5,503 ms ve 5,319 ms). İkisi de INT8 D2 final'ın (3,796 ms graph'lı) gerisinde. Doğrulukta diag 0,19, fp8-fp16 0,11 puan kayıpta.

### 2.2 Adım 2: batch 4 ve 8

Süreler **kare başına** (batch süresi / N). Her yapılandırma 3 build, üç üye aynı turda dönüşümlü, saat kilitli, engine'ler sabit batch'le ve batch 1'in Q/DQ'lu ONNX'inden yalnızca girdi batch boyutu değiştirilerek build edildi. **Yöntem notu:** her ölçümde 8 ayrı görüntü kullanıldı (D2'nin batch ölçümünde 64), bütün yapılandırmalarda, batch'lerde ve boyutlarda aynı; 1920×1088 batch 8'de 64 girdi belleğe sığmayabilirdi (Taylan'ın 20 Aralık yönü). **Kaynak farkı:** 640 turları `latency.py` (model-only) ve graph ölçümünü, 1920 turları yalnızca graph ölçümünü (graph'lı ve graph'sız model-only) içerir (`--graph-only`; end-to-end CPU ön işlemesi 1920 batch 8'de saatler sürecekti). 1920'de graph'sız sütun graph ölçümünün "plain" modundan gelir. Satırlar: `results/EK.jsonl` (640), `results/EK_graph.jsonl` (hepsi).

Girdi 640, batch 4, tur 20261220-161804. Süreler kare başına (batch süresi / 4).

| Yapılandırma | Kare başına model-only (ms) [build aralığı] | Kare başına graph'lı (ms) [build aralığı] | Batch süresi, graph'lı (ms) | Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Model-only, INT8'e göre | Graph'lı, INT8'e göre |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 (AutoCast) | 1,222 [1,205–1,289] | 0,985 [0,980–0,986] | 3,940 |  |  | %10,3 | %16,3 |
| INT8 D2 final | 1,108 [1,107–1,116] | 0,847 [0,841–0,852] | 3,387 | %-9,3 | %-14,0 |  |  |
| fp8-fp16 | 1,168 [1,162–1,189] | 0,941 [0,936–0,952] | 3,765 | %-4,4 | %-4,4 | %5,4 | %11,2 |

Girdi 640, batch 8, tur 20261220-164226. Süreler kare başına (batch süresi / 8).

| Yapılandırma | Kare başına model-only (ms) [build aralığı] | Kare başına graph'lı (ms) [build aralığı] | Batch süresi, graph'lı (ms) | Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Model-only, INT8'e göre | Graph'lı, INT8'e göre |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 (AutoCast) | 1,031 [1,030–1,032] | 0,938 [0,936–0,945] | 7,507 |  |  | %15,9 | %21,6 |
| INT8 D2 final | 0,889 [0,873–0,897] | 0,772 [0,768–0,773] | 6,173 | %-13,7 | %-17,8 |  |  |
| fp8-fp16 | 1,017 [1,017–1,019] | 0,926 [0,925–0,933] | 7,411 | %-1,3 | %-1,3 | %14,4 | %20,1 |

Girdi 1920x1088, batch 4, tur 20261222-082635. Süreler kare başına (batch süresi / 4).

| Yapılandırma | Kare başına model-only (ms) [build aralığı] | Kare başına graph'lı (ms) [build aralığı] | Batch süresi, graph'lı (ms) | Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Model-only, INT8'e göre | Graph'lı, INT8'e göre |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 (AutoCast) | 5,805 [5,778–5,807] | 5,598 [5,588–5,609] | 22,392 |  |  | %38,1 | %40,4 |
| INT8 D2 final | 4,204 [4,203–4,250] | 3,988 [3,986–3,997] | 15,951 | %-27,6 | %-28,8 |  |  |
| fp8-fp16 | 5,428 [5,405–5,435] | 5,205 [5,196–5,218] | 20,822 | %-6,5 | %-7,0 | %29,1 | %30,5 |

Girdi 1920x1088, batch 8, tur 20261222-084918. Süreler kare başına (batch süresi / 8).

| Yapılandırma | Kare başına model-only (ms) [build aralığı] | Kare başına graph'lı (ms) [build aralığı] | Batch süresi, graph'lı (ms) | Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Model-only, INT8'e göre | Graph'lı, INT8'e göre |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 (AutoCast) | 5,587 [5,548–5,593] | 5,498 [5,454–5,504] | 43,982 |  |  | %35,0 | %36,3 |
| INT8 D2 final | 4,139 [4,111–4,157] | 4,034 [4,004–4,050] | 32,275 | %-25,9 | %-26,6 |  |  |
| fp8-fp16 | 5,490 [5,453–5,526] | 5,405 [5,356–5,431] | 43,237 | %-1,7 | %-1,7 | %32,7 | %34,0 |

Özet (batch 1 değerleri FP8 fazının raporundan: `reports/FP8_2026-12-20.md`; 640'ta graph'lı fp8-fp16 %-10,1, INT8 %-16,8; 1920'de fp8-fp16 %-15,6 ve INT8 %-27,1 yukarıdaki 2.1 tablosundan):

| Girdi | Batch | fp8-fp16 / FP16, model-only | fp8-fp16 / FP16, graph'lı | fp8-fp16 / INT8, model-only | fp8-fp16 / INT8, graph'lı | Kare başına FP16, graph'lı (ms) | Kare başına fp8-fp16, graph'lı (ms) | Kare başına INT8, graph'lı (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 4 | %-4,4 | %-4,4 | %5,4 | %11,2 | 0,985 | 0,941 | 0,847 |
| 640 | 8 | %-1,3 | %-1,3 | %14,4 | %20,1 | 0,938 | 0,926 | 0,772 |
| 1920 | 4 | %-6,5 | %-7,0 | %29,1 | %30,5 | 5,598 | 5,205 | 3,988 |
| 1920 | 8 | %-1,7 | %-1,7 | %32,7 | %34,0 | 5,498 | 5,405 | 4,034 |

**Ölçüm (tablolardan okunan):** FP8'in FP16'ya göre kazancı batch büyüdükçe iki girdi boyutunda da küçülüyor (graph'lı, kare başına: 640'ta batch 1 %10,1, batch 4 %4,4, batch 8 %1,3; 1920'de %15,6, %7,0, %1,7). INT8 D2 final'ın kazancı korunuyor (640: %16,8, %14,0, %17,8; 1920: %27,1, %28,8, %26,6). fp8-fp16, INT8'e göre graph'lı 640'ta batch 4'te %11,2, batch 8'de %20,1, 1920'de %30,5 ve %34,0 yavaş.

**Çıkarım (ölçülmemiş):** batch büyüdükçe FP16'nın kare başına süresi düşüyor (640: 0,985 → 0,938 ms graph'lı) ve FP8'in başlangıçtaki avantajının bir kısmı kernel başlatma ve ek Q/DQ dönüşüm maliyetinin payına bağlıysa o pay batch'le sulanır. Bunu kernel adlarıyla ya da layer sürelerinin batch'e göre dökümüyle doğrulamadım; 640 batch 1'de FP8 graph'sızın FP16'dan yavaş olması da aynı çıkarıma dayanıyor ve doğrulanmadı.

**Batch N modellerinin batch 1 ile aynı olduğunun kontrolü** (Taylan'ın 20 Aralık yönü): batch N modeli batch 1'in Q/DQ'lu ONNX'inden yalnızca girdi batch boyutu değiştirilerek üretildi (`GatherElements` broadcast etmediği için `anchors` sabiti N kez tekrarlandı). Q ve DQ sayıları (fp16 0, fp8-fp16 248, INT8 263 çift), bütün activation ve weight scale'leri ve DQ okuyan node'lar batch 1'le aynı (`scripts/ek_batch.py onnx` farklıysa duruyor). ONNX Runtime'da (graph optimizasyonu kapalı) 12 model için batch N çıktısı her görüntünün batch 1 çıktısıyla D2'nin tespit kuralıyla karşılaştırıldı; hepsi geçti (en kötü: INT8 1920 batch 8, 69 tespitten 65'i bulundu). Kayıtlar: `results/EK_batch_<yapılandırma>-<boyut>_b<N>.json`.

**TensorRT batch kontrolü** (`scripts/ek_batch_check.py`, 64 val görüntüsü, batch N engine'i build 1 ile batch 1 engine'i build 1 karşılaştırması, ayrıca batch 1'in 2. build'i gürültü tabanı olarak). Kayıt: `results/EK_batch_check.jsonl`.

| Girdi | Batch | Yapılandırma | Batch 1 engine'inin tespiti (skor ≥ 0,5) | Batch N'de bulunan | Batch N'de yeni | Batch 1'in 2. build'inde bulunan | Orada yeni |
|---|---:|---|---:|---:|---:|---:|---:|
| 640 | 4 | fp16 | 637 | 635 | 3 | 635 | 1 |
| 640 | 4 | int8 | 639 | 571 | 53 | 582 | 56 |
| 640 | 4 | fp8 | 607 | 576 | 43 | 569 | 52 |
| 640 | 8 | fp16 | 637 | 634 | 1 | 635 | 1 |
| 640 | 8 | int8 | 639 | 579 | 55 | 582 | 56 |
| 640 | 8 | fp8 | 607 | 580 | 43 | 569 | 52 |
| 1920 | 4 | fp16 | 603 | 599 | 4 | 597 | 3 |
| 1920 | 4 | int8 | 586 | 520 | 82 | 504 | 92 |
| 1920 | 4 | fp8 | 594 | 549 | 42 | 564 | 39 |
| 1920 | 8 | fp16 | 603 | 601 | 3 | 597 | 3 |
| 1920 | 8 | int8 | 586 | 512 | 80 | 504 | 92 |
| 1920 | 8 | fp8 | 594 | 544 | 48 | 564 | 39 |

**Ölçüm:** FP16'da batch N, batch 1'le (3–4 yeni tespit) ve batch 1'in kendi 2. build'iyle (1–3) uyumlu. INT8 ve FP8'de batch N'de 40–82 yeni tespit çıkıyor, ama batch 1'in kendi 2. build'i de aynı mertebede sapıyor (INT8: 56 ve 92, FP8: 39–52). Yani sapma batch'ten değil, build'ler arası farktan (kernel ve tactic seçimi) geliyor; batch N'in batch 1'le sistematik bir uyuşmazlığı gözlenmedi. Bu ölçülen; nedenini (tactic seçimi) kernel adlarıyla doğrulamadım.

### 2.3 Adım 3a: kaybın yeri, 640

D2c'nin "first-high" (TensorRT 0,5124, ONNX Runtime 0,5121) ve "first-typical" (0,5204, ONNX Runtime 0,5202) modelleri (`results/D2c.jsonl`, `results/D2c_ort.jsonl`). Scale'ler tensör tensör karşılaştırıldı (`results/EK_d2c_scales.json`, bağıl değişim = |typical − high| / max(typical, high)); sonra "first-high" modelinde seçilen tensörlerin scale'leri (Q/DQ scale initializer'ları) "first-typical"dan alındı (`scripts/ek_d2c.py swap`), mAP önce ONNX Runtime'da (graph optimizasyonu kapalı) ölçüldü, 1–2 takas TensorRT'de build 1 ile doğrulandı.

Karşılaştırılan tensör: 140 (yalnızca birinde olan: 0), scale'i değişen: 135.

| Takas (first-high modelinde scale'leri first-typical'dan alınan) | Tensör | mAP ORT | mAP TensorRT build 1 | Kayıt |
|---|---:|---:|---:|---|
| hepsi (kontrol) | 140 | 0,5202 | ölçülmedi | `results/EK_d2c_swap_all.json`, `results/EK_d2c_ort.jsonl` |
| en çok değişen ilk 10 | 10 | 0,5131 | ölçülmedi | `results/EK_d2c_swap_top10.json`, `results/EK_d2c_ort.jsonl` |
| en çok değişen ilk 30 | 30 | 0,5211 | 0,5208 | `results/EK_d2c_swap_top30.json`, `results/EK_d2c_ort.jsonl`, `EK_dfine-m_int8_tf32-on-d2c-swap-top30-b1_trt-eval_20261222-161641` |
| decoder bloğu | 67 | 0,5134 | ölçülmedi | `results/EK_d2c_swap_dec.json`, `results/EK_d2c_ort.jsonl` |
| encoder bloğu | 70 | 0,5132 | ölçülmedi | `results/EK_d2c_swap_enc.json`, `results/EK_d2c_ort.jsonl` |
| backbone çıkışları | 3 | 0,5204 | 0,5211 | `results/EK_d2c_swap_bb.json`, `results/EK_d2c_ort.jsonl`, `EK_dfine-m_int8_tf32-on-d2c-swap-bb-b1_trt-eval_20261222-161326` |

Bloklara göre ortalama bağıl değişim (`results/EK_d2c_scales.json`, `blocks`): `pre_bbox_head` (1 tensör) 0,39, `dec_bbox_head.N` (8) 0,35, `lateral_convs` (2) 0,34, `Concat` (4) 0,29, backbone `stages.N/blocks` (3) 0,26, `encoder.N/layers.N` (6) 0,25. En çok değişen tensör: `dec_bbox_head.0/act_1/Relu_output_0` (0,709; high 0,1842, typical 0,0536). Backbone çıkışlarının üçü sırayla 22., 36. ve 93. sırada (bağıl değişim 0,373, 0,296 ve 0,111).

**Ölçüm:** kontrol çalıştı (140 tensörün hepsi takas edilince ORT 0,5202, "typical"ın ORT sayısıyla aynı). En çok değişen ilk 10 tensör, decoder bloğu (67 tensör) ve encoder bloğu (70) 0,5121'den yalnızca 0,5131–0,5134'e çıkardı, yani kaybın yaklaşık 1/8'ini geri getirdi. Backbone'dan encoder'a giren üç tensör ise tek başına ORT'de 0,5204'e (kaybın tamamı), TensorRT'de 0,5211'e çıkardı. Bu üç tensör `encoder/input_proj.0/1/2` Conv'larının girdisidir (INT8 Q/DQ'larının scale'i, `first-high` ONNX'inde izlendi). İlk 30 tensör (içinde bu üçünden ikisi ve decoder/encoder tensörleri var) ORT 0,5211, TensorRT 0,5208 verdi. **Çıkarım (doğrulanmadı):** kaybın büyük kısmı bu üç girdinin kalibrasyon aralığından geliyor; ilk görüntü entropy histogramının başlangıç aralığını belirlediği için ilk görüntüye en duyarlı yer burası olabilir. Tek tek tensör takasıyla (hangisi gerekli) doğrulanmadı; seçilen 1–2 takas build 1 ile, build 2 ve 3 yok.

### 2.4 Adım 3b: 1920'de ilk görüntü

F1920b'nin uyarlanmış ağırlıkları, F1920c'nin 1920×1088 kalibrasyon listesi (D2'nin 500 görüntüsü), INT8 D2 final yerleşimi (150 node), entropy; yalnızca listenin ilk görüntüsü değişti. Seçim D2c'nin kuralı: F1920 FP32 modelinde (ONNX Runtime) görüntü başına en yüksek sınıf skoru, "high" en yüksek (skor 0,9751), "typical" ortanca (0,9304); F1920c'nin kendi ilk görüntüsü (000000522195.jpg, skor 0,9451) 0,5041 vermişti (FP16 0,5142, kayıp 1,01 puan; `F1920c_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-eval_20261219-020906`). TensorRT build 1, val2017'nin tamamı, ayrıca aynı INT8 ONNX'i ONNX Runtime'da (`results/EK_d2c1920_ort.jsonl`, 1920 ön işlemesiyle). Seçim kaydı: `results/EK_d2c1920_first_images.json`.

| İlk görüntü | Dosya | mAP TensorRT build 1 | FP16'ya göre kayıp (puan) | AP small | mAP ONNX Runtime | run_id |
|---|---|---:|---:|---:|---:|---|
| high | 000000009478.jpg | 0,3266 | 18,76 | 0,2839 | 0,3279 | `EK_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-first-high-b1_trt-eval_20261220-183659` |
| typical | 000000187914.jpg | 0,4465 | 6,77 | 0,3478 | 0,4446 | `EK_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-first-typical-b1_trt-eval_20261222-104223` |

**Ölçüm / cevap:** evet, 1920'deki INT8 kaybı ilk görüntüye çok duyarlı. F1920c'nin ilk görüntüsüyle 1,01 puan olan kayıp, tipik bir görüntüyle 6,77, yüksek skorlu görüntüyle 18,76 puan. Bu, 640'taki D2c'den (0,99 puana kadar) çok daha büyük bir duyarlılık. ONNX Runtime iki sonucu da 0,002 puan içinde doğruladı (0,4446 ve 0,3279), yani sonuç TensorRT'ye özgü bir hata değil. **Sınır:** her biri tek build ve tek görüntü; build 2 ve 3 koşulmadı. F1920c'nin kendi ilk görüntüsü skor sırasında 347/500'de (typical 251, high 500) ve 0,5041 verdi; üç noktayla kaybın skorla ilişkisi hakkında genelleme yapılamaz. Nedenini (örneğin görüntünün aktivasyon aralığı, F1920 kalibrasyonunda Q/DQ scale'lerinin hangi tensörlerde değiştiği) ölçmedim.

## 3. Ne yapıldı

- Worktree `~/projects/dfine-tq-worktrees/ek-olcumler`, branch `feature/ek-olcumler` (master'dan, FP8 release merge'ünden sonra). Ortam: ana `.condaenv`, TensorRT 11.5, ModelOpt 0.49.0, ONNX Runtime 1.30.0. Her GPU işi `scripts/gpu_run.sh` altında, saat 2505 MHz'e kilitli, her adımdan önce `df -BG /mnt/c` (93–112 GB boş).
- **Adım 1:** `scripts/ek_run.py build-diag` (3 build), `round --set diag1920`, `check`.
- **Adım 2:** `scripts/ek_batch.py onnx | verify | build | latency | graph | round` (36 build, hepsi geçerli, hiçbir hücre belleğe sığmamazlık göstermedi), 1920 turları `results/logs/ek2_rounds1920.sh` (`--graph-only`), TensorRT kontrolü `scripts/ek_batch_check.py` (`results/logs/ek_check_chain.sh`).
- **Adım 3a:** `scripts/ek_d2c.py compare | swap | ort | trt` (`results/logs/ek3a_chain.sh`, `ek3a_trt_chain.sh`). D2c'nin iki ONNX'i `d2c` worktree'sinin `engines/D2_onnx/` dizinindeydi; ana `engines/D2_onnx/`'e sembolik bağ eklendi (git dışı).
- **Adım 3b:** `scripts/ek_d2c.py choose1920 | quantize1920 | derive1920 | trt1920`, ORT için `results/logs/ek_ort1920.py` (`d4_run.use_1920_preprocess` ile `d2_diag.py`), zincirler `results/logs/ek3b_chain.sh`, `ek_tuesday_chain.sh`, `ek_ort1920_chain.sh`.
- 22 Aralık'ta bütün ölçüm satırları `-dirty` değil (`grep -c dirty results/EK*.jsonl` hepsinde 0); `scripts/` ve diğer tracked dosyalar ölçümler bitene kadar değiştirilmedi.

## 4. Protokolden sapmalar

1. **Batch ölçümünde 8 ayrı girdi** (D2'de 64): Taylan'ın yönüyle, her yapılandırma ve boyutta aynı.
2. **Batch N modelleri yeniden quantize edilmedi**, batch 1 modelinden türetildi (Taylan'ın yönü); D2'nin 640 batch engine'leri kullanılmadı, hepsi yeniden build edildi.
3. **1920 turları yalnızca graph ölçümü** (`--graph-only`); `latency.py`'nin end-to-end ölçümü yok. Graph'sız model-only sayıları graph ölçümünün "plain" modundan (aynı süreç, aynı saat kilidi), 640 turlarında `latency.py`'den. İki kaynak aynı turda karşılaştırılmaz; her tur kendi içinde tutarlı. Taylan'ın soru 2'si (aşağıda).
4. **3a ve 3b: build 1'in ötesine geçilmedi.** D2c'de olduğu gibi 3a'da tek build; 3b'de yalnızca build 1 (Taylan'ın "TensorRT, build 1"i).
5. **ONNX Runtime doğrulamaları** graph optimizasyonu kapalı (`d2_diag.py` gibi).
6. `scripts/ek_report.py`'de yama: 1920 turlarının yalnızca graph satırları olduğunu tanıyan `rounds()` ve `find_round()` (ölçümler bittikten sonra tracked dosyaya alındı).

## 5. Beklenmeyen durumlar

- **Batch N'de `GatherElements`** batch 1'in `anchors` sabitini [1, A, 4] bekliyor, batch N'de sınır hatası verdi; sabit N kez tekrarlanarak çözüldü, başka node'a dokunulmadı; ONNX Runtime doğrulaması geçti.
- **İlk doğrulama ölçütü yanlıştı** (sıra sıra karşılaştırma; düşük skorlu sorguların sırası top-k eşitliklerinde değişiyor), eşleştirmeli ve D2'nin tespit kuralıyla değiştirildi. **ONNX Runtime graph optimizasyonu açıkken** INT8 1920 sıfır tespit verdi; `ORT_DISABLE_ALL` ile düzeldi.
- **İlk 640 ve 1920 turları script hatasıyla düştü** (`--config` seçenekleri; 1920'de engine adında `1920x1088` olmaması yüzünden girdinin 640 sanılması). Logları `results/logs/ek2_first_attempts/` altında, notla; ilk 640 turunun üç satırı `invalid` işaretli.
- **Log silme (bir kez):** 20 Aralık'ta ilk (hatalı) ONNX doğrulamasının altı logunu yeniden koşmadan sildim. Kuralın tersi; geri getirilemedi. Sonra hatalı koşuların çıktıları taşındı ve not düşüldü, başka silme yok. Yarıda kesilen "typical" kalibrasyonunun logu `results/logs/ek3b_killed/` altında; aynı adlı log yeniden koşunun çıktısı olarak `results/logs/ek3b_quantize1920___first_typical.log`'ta (git geçmişinde eski hâli var).
- **Fark yaratan sonuçlar:** 3b'de iki ilk görüntü de INT8 D2 final'ı çok düşürdü; ilk başta hata olabilir diye ORT'de doğrulandı, doğruladı.
- **GPU kilidini başka bir oturum** (`pr27859`) 20 Aralık'ta tuttu; benim işlerim kendi sıramda koştu.

## 6. Çözülemeyen hatalar

Yok.

## 7. Taylan'ın kararını bekleyen sorular

1. **Yazıda 3b:** "1920'de INT8 kaybı ilk görüntüye çok duyarlı" iddiası kullanılabilir mi? Ölçümler tutarlı (TensorRT ve ORT) ama iki ayrı görüntü ve tek build. İstenirse build 2 ve 3 (yaklaşık 25 dakika/build) ve kalan 498 görüntüden birkaç rastgele ilk görüntü (her biri 66 dakika kalibrasyon) ile genelleme eklenebilir.
2. **3a bulgusu:** "kayıp üç backbone çıkışının scale'inden geliyor" yazıda kullanılsın mı? Ölçülen: ORT ve TensorRT'de bu üç tensörün takası kaybı kapatıyor; ama tek tek takas, build 2–3 ve 1920'de aynı yer test edilmedi. İstenirse 1920'de de aynı takas (F1920c'nin "high"ı ile "F1920c ilk görüntü" arasında) denenebilir.
3. **Adım 2'nin 1920 kısmı `--graph-only` ile yeterli mi?** Tam end-to-end istenirse `scripts/ek_batch.py round --size 1920 --batch N` (graph-only'siz) tur başına birkaç saat sürer.
4. **`feature/ek-olcumler` merge:** ölçümler bitti, branch'te yalnızca yeni dosyalar ve bir tracked dosya yaması (`ek_report.py`, yeni). Merge onayı bekleniyor.

## 8. Branch ve commit durumu

- Branch: `feature/ek-olcumler`, worktree `~/projects/dfine-tq-worktrees/ek-olcumler`, master'dan. Merge'e hazır; onay bekliyor. Hiçbir şey push edilmedi, master'a dokunulmadı. Commit'ler 22 Aralık 19:00'dan sonra (hafta içi kuralı), tarihler değiştirilmedi.
- Büyük, yeniden üretilebilir dosyalar (silinmedi, git dışında): `engines/EK_*.engine` (~81 dosya, ~13 GB), `engines/EK_batch/*.onnx` (485 MB), `engines/EK_d2c/*.onnx` (6 swap modeli), `engines/D2_onnx/dfine-m_int8_f1920-1920x1088-*-first-{high,typical}.onnx` (4 dosya). Üreten: `scripts/ek_run.py`, `ek_batch.py`, `ek_d2c.py`. Rakamların kaynağı oldukları için sonuçlar için gerekli.
- `git branch --no-merged master`:
```
* feature/ek-olcumler
  feature/r1-release
  feature/r1-release-clean
  feature/r1-release-final
```

## 9. Sonraki faz / devam için öneri

Önce Taylan'ın soruları (bölüm 7). Yazı için en değerli ek ölçüm: 1920'de (ve 640'ta) ilk görüntü duyarlılığını birkaç görüntüyle genellemek ve backbone çıkış scale'lerinin kalibrasyonunu (ilk görüntüden bağımsız, örneğin max ya da percentile) INT8 D2 final için denemek; D2c'nin 640 bulgusu bunu destekliyor ama 3b'de 1920'de aynı yer test edilmedi. Ek paket gerekmiyor, mevcut script'ler (`ek_d2c.py`) yeterli.
