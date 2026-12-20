# FP8: D-FINE-M'de FP8, INT8 ve FP16 karışımları, 19–20 Aralık 2026

TensorRT 11.5.0.63, ModelOpt 0.49.0, ONNX Runtime 1.30.0, RTX 4080, WSL2, saat 2505 MHz'e kilitli. Tablolar `scripts/fp8_report.py` ile `results/` dosyalarından üretildi (komutlar her başlıkta). "Puan", mAP yüzdesinin puanıdır (0,01 mAP = 1 puan).

## 1. Özet

D-FINE-M'de FP8 (E4M3, ModelOpt explicit Q/DQ, strongly typed) 640 ve 1920×1088'de FP16 (AutoCast) ve INT8 D2 final ile aynı turda ölçüldü. **Dört yapılandırmadan ikisi, FP8 ve INT8'i aynı ağda karıştıranlar (`fp8-int8`, `fp8-int8-fp16`), bu GPU'da kurulamadı:** TensorRT 11.5 ve 10.16 bunu yalnızca Blackwell+ için kabul ediyor; bu ikisi için yalnızca ONNX Runtime simülasyonu var. Kurulabilenler arasında doğrulukta en iyisi `fp8-fp16` (encoder ve decoder FP8, backbone ve attention FP16): FP16'ya göre kayıp 640'ta 0,16, 1920'de 0,11 puan (INT8 D2 final: 0,24 ve 1,01); ama hızda INT8 D2 final'ı geçmiyor: 640 batch 1'de model-only FP16'dan bile yavaş (graph'lı %10 hızlı), 1920'de FP16'dan %15,7 hızlı ve INT8 D2 final'dan %8,3 yavaş. Koordinat aritmetiğini de FP8 yapmak mAP'i 14,5 puan düşürüyor. Sonraki faz için koşul tanımlanmamıştı; karar bekleyen sorular bölüm 7'de.

## 2. Sonuç tabloları

### 2.1 Tek tablo (`python scripts/fp8_report.py main`)

Hız: batch 1, kilitli saat, her yapılandırma 3 build, bir boyuttaki bütün üyeler aynı turda ve dönüşümlü; her hücrede build'lerin medyanı. mAP: val2017'nin tamamı (5000 görüntü), TensorRT, build 1. 1920 mAP yalnızca 640'ta FP16'ya göre kaybı 1 puanın altında kalanlar için ölçüldü (`fp8-full-coord` ve karışık olanlar için ölçülmedi). Fark sütunları "model-only / graph'lı" sırasıyla, negatif = daha hızlı. 640'taki FP16 ve INT8 D2 final, D1/D1b ve D2'nin engine'leri; 1920'dekiler F1920c'nin engine'leri (uyarlanmış ağırlıklar, FP8 engine'leriyle aynı ağırlıklar). Layer sütunu build 1'in hesap layer'ları (conv, gemm, fused MHA), kernel sınıfına göre; ayrıntı 2.4'te.

@MAIN@

`fp8-int8` ve `fp8-int8-fp16`: **engine yok**, bkz. 2.3 ve bölüm 6. Koordinatlar FP8 olunca (`fp8-full-coord`) 1920'de mAP ölçülmedi, 640'ta çöküş var.

### 2.2 Hız ayrıntısı

640 (`python scripts/fp8_report.py speed --size 640`):

@SPEED640@

1920×1088 (`python scripts/fp8_report.py speed --size 1920`):

@SPEED1920@

Kilitten sapan saat örneği: 1920 turunda iki tekrarda birer örnek 15 MHz toleransının dışına çıktı (`fp8-full-1920` build 2 r3 ve `fp8-fp16-1920` build 2 r1); bu tekrarlar atılmadı, medyana etkisi ayrıca ölçülmedi (bir örnek, tekrarın yüzlerce örneği arasında). Sayılar satırların `note` alanında. Plain ve graph'lı çıktılar, her FP8 engine'in build 1'inde 64 girdide bayt bayt aynı (2.6).

### 2.3 Doğruluk: TensorRT ve ONNX Runtime, 640 (`python scripts/fp8_report.py interim`)

@INTERIM@

ONNX Runtime ile TensorRT farkı en çok 0,09 puan. `fp8-full` ve `fp8-full-coord` aynı sayıyı veriyor. Yani FP8 attention'da D2'deki fused MHA hatasının kalıbı (TensorRT'nin ONNX Runtime'dan çok düşük çıkması) yok; 10.16 karşılaştırması gerekmedi. ONNX Runtime 1920'de ölçülmedi (istenmedi). `fp8-int8` ve `fp8-int8-fp16` satırlarındaki ONNX Runtime sayısı yalnızca Q/DQ modelinin simülasyonudur, bir engine sonucu değildir.

### 2.4 Layer precision (`python scripts/fp8_report.py layers`)

Her engine'in build 1'i, engine inspector dökümünden (`results/layers/<run_id>.json`, `scripts/fp8_layers.py`). "Tensor tipine göre" sütunu protokolün sınıflarıdır: bir layer FP8 okuyup FP16 yazıyorsa "FP8+Half". "Hesap layer'ı" sütunları conv, gemm ve fused MHA layer'larını kernel sınıfına göre sayar. Son sütun, Q/DQ koyduğum Conv/MatMul/Gemm node'larından FP8 kernel'e düşmeyenleri gösterir.

@LAYERS@

- **Q/DQ koyduğum bir FP8 node FP8 kernel'e düşmedi:** her FP8'li engine'de yalnızca `dec_score_head.3/MatMul` (son decoder'ın skor başı). Onu içeren layer FP16 gemm kernel'iyle (`sm80_xmma_gemm_f16f16...by_fusion_tactic`) fused çalışıyor. Diğer bütün Conv, Gemm ve MatMul'lar (attention MatMul'ları fused MHA içinde) FP8 kernel'de.
- **fp8-full ve fp8-full-coord'un fused MHA layer'ları FP8 girdi, FP8 çıktı**; fp8-fp16'nın ki FP16 girdi, FP8 çıktı (çıktı, out_proj'un FP8 girdisi). INT8 D2 final'ın fused MHA layer'ı FP16 girdi, INT8 çıktı.
- **ModelOpt FP8'de bazı node'ları kendisi dışarıda bıraktı** (`results/FP8_quantize_max-n500.json`, `excluded_nodes`): 24 Conv (ModelOpt'un FP8 kuralı, `modelopt/onnx/quantization/graph_selection.py` satır 210: giriş veya çıkış kanalı 16'dan küçük convolution'lar ve filtre boyutu sınırı), 11 MatMul (GEMV ve küçük). 1920'de aynı sayılar. Bu yüzden "backbone FP8" yapılandırmalarında backbone'un yalnızca 40 node'u FP8; kalanı FP16.

### 2.5 Hangi bölüm FP8 kaybını getiriyor (tanı, `python scripts/fp8_report.py diag`)

Ek ve istenmeyen: `fp8-full` ile `fp8-fp16` arasındaki 0,8 puanın backbone'dan mı attention'dan mı geldiğini ayırmak için iki yapılandırma, tek build, yalnızca 640 doğruluğu (TensorRT). Hız ölçülmedi.

@DIAG@

Kayıp backbone'un FP8 olmasından geliyor; attention'ı FP8 yapmak doğruluğa bir şey katmıyor (0,5208 ve 0,5207).

### 2.6 CUDA Graph denetimi (`python scripts/fp8_report.py graphcheck`)

@GRAPHCHECK@

Glob geçersiz kıldığım ilk fp8-full build 1 engine'ini de aldı (`...fp8-full-b1_trt-build_20261219-205802`, satır "invalid" build'e ait); bu satırı kullanmadım.

### 2.7 Satırlar

Engine build'leri (3'er, kilitli saat; her birinin build satırı `results/FP8.jsonl`, FP16 ve INT8 D2 final için ilgili fazın dosyasında):

@BUILDS@

Hız turları: 640 `20261219-213603`, 1920 `20261219-221644`. Satırlar `results/FP8.jsonl` (`*_trt-latency_*`) ve `results/FP8_graph.jsonl`. mAP satırları:

@IDS@

Karışık modellerin Q/DQ kayıtları `results/FP8_mix_*.json`, FP8 tabanları `results/FP8_quantize_max-n500.json` ve `results/FP8_quantize_f1920-1920x1088-max-n500.json`, build hatası `results/FP8_build_failures.json`, layer analizi `results/FP8_layer_precision.json`.

## 3. Ne yapıldı (ayrıntılı)

**Ölçülen, dokümanda (kaynakta) yazan ve çıkarım olan şeyler ayrı işaretli.**

1. **FP8 tabanı** (`scripts/fp8_quantize.py`): ModelOpt `quantize(quantize_mode="fp8", calibration_method="max")`, 500 train2017 görüntüsü (D2'nin seed 0 listesi, `results/D2_image_lists/train2017_seed0_n500.json`), D2'nin ön işlemesi, FP16 high precision, ModelOpt'a geçici kopya. 1920'de F1920c'nin uyarlanmış FP32 ONNX'i ve 1920×1088 ön işlemesi. Sonuç: 228 node'da Q/DQ (Conv 93, MatMul 68, Add 61, Gemm 5, LayerNorm 1), Q/DQ'lar FLOAT8E4M3FN, calibration 42 s (640) ve 67 s (1920).
2. **Calibration (kaynakta yazan):** ModelOpt 0.49.0'ın `quantize()` fonksiyonu `quantize_mode=fp8` için `calibration_method or "entropy"` kullanıyor, yani **kod varsayılanı entropy, görevdeki "(max)" değil**. Ama FP8 akışı (`modelopt/onnx/quantization/fp8.py`) INT8 calibration yapıp scale'leri 448/127 ile çeviriyor ve `int8_to_fp8` docstring'i "bu dönüşüm yalnızca max calibration'lı INT8 modellerde çalışır" diyor. Görevde `max` istendiği için `max` kullanıldı ve entropy ile FP8 denenmedi. INT8 kısımlar D2'nin entropy-500 scale'leri.
3. **FP8 ve INT8'i aynı grafikte karıştırma** (`scripts/fp8_mix.py`): ModelOpt çağrı başına tek mod alıyor, tek geçişte iki tip çıkmıyor. İki geçiş yerine Q/DQ düzenleme: FP8 tabanı ve D2'nin INT8 tabanı (aynı FP32 dosya, aynı 500 görüntü) Q/DQ'suz hâlde aynı grafik (script denetliyor, aynı node'lar ve ağırlıklar). `d2_derive.derive()` ile her tabandan kendi node kümesinin modeli çıkarılıyor, sonra her node girdilerini kendi tipinin modelinden okuyor ve ilgili Q/DQ çifti scale'leriyle şablona kopyalanıyor. Scale'ler yeniden hesaplanmadı. Doğrulama: INT8 bölgesi D2 final'ın Q/DQ node'ları, scale'leri ve bağlantılarıyla aynı (263 Q node, 0 farklı scale, 0 farklı bağlantı); `fp8-full-coord` FP8 tabanla aynı. Düğüm kümeleri `scripts/fp8_mix.py` başlığında. Koordinat aritmetiği (D2 final'ın desenleri) `fp8-full-coord` dışında hepsinde FP16.
4. **Build'ler** (`scripts/fp8_run.py build`): `build_trt.build`, kilitli saat, 3 build, tf32 on (strongly typed, FP8 tipleri ONNX'ten), `build_time_s` 27–33 s. `df -BG /mnt/c`: her adımdan önce 112–116 GB boş (`results/logs/*.log`).
5. **Doğruluk:** `eval_coco.py` (d4_run.eval_engine), val2017'nin tamamı, TensorRT build 1; FP16 ve INT8 D2 final aynı turda yeniden ölçüldü ve eski değerlerle aynı çıktı (640: 0,5223 ve 0,5199; 1920: 0,5142 ve 0,5041). ONNX Runtime: `d2_diag.py`, CUDA provider (FP8 Q/DQ'yu çalıştırıyor), 640'ta beş model.
6. **Hız:** D2yan yöntemi: `latency.py` (3 tekrar × 1000 çağrı, model-only ve end-to-end) ve CUDA Graph'lı/graph'sız model-only (3'er tekrar), her build için sırayla, bütün üyeler aynı turda dönüşümlü (`fp8_run.py round`).
7. **Layer analizi:** `scripts/fp8_layers.py`, bölüm 2.4.
8. **Kaynak sınırı:** yalnızca bu repo ve kurulu paketler; ModelOpt kaynağı okundu (sürüm 0.49.0, `.condaenv`). NVIDIA dokümanı okunmadı; görevdeki "depthwise/group convolution ve kanal sayısı 16'nın katı olmayan convolution'larda FP8 kernel yok" bilgisini ModelOpt'un conv dışlama kuralı (kanal < 16) kısmen doğruluyor, depthwise/group kısmını kontrol etmedim.

**Çıkarım olanlar (ölçülmedi):**
- 640'ta FP8 engine'lerinin plain ile graph'lı süreleri arasındaki büyük fark (örneğin 2,9 ve 1,6 ms), CPU'dan kernel başlatma maliyetinin payının yüksek olduğunu düşündürüyor; FP8 engine'lerinde layer sayısı FP16'dan fazla (465 ve 427, 2.4). Bu bir çıkarım, kernel başlatma süresi ayrıca ölçülmedi.
- Backbone'un FP8'e duyarlı olmasının nedeni (E4M3'ün küçük mantisi, backbone'un dar dağılımları gibi) incelenmedi.
- 1920'de FP8 engine'lerinin dosya boyutu (223–228 MiB) FP16'nın (71 MiB) üç katı; nedeni araştırılmadı. 640'ta FP8 engine'leri FP16'dan küçük (61–67 ve 67 MiB).

**Ek, istenmeyen:** `fp8-bb` ve `fp8-attn` tanı yapılandırmaları (2.5); IProfiler ile blok süreleri `results/FP8_profile.jsonl`'a yazıldı ama kullanılmadı (bölüm 5).

## 4. Protokolden sapmalar

- **Mixed precision kurulamadı** (bölüm 6): görevdeki dört yapılandırmanın ikisi ölçülemedi; protokolün kendisi değişmedi.
- **Referanslar yeniden build edilmedi.** 640'ta FP16 ve INT8 D2 final için D1/D1b ve D2'nin 3'er engine'i, 1920'de F1920c'nin 3'er engine'i aynı turda yeniden ölçüldü. Engine'ler bu fazda üretilmediği için kilitli saatle üretildiklerini ilgili fazların kayıtlarına dayanarak söylüyorum (`clock_mode` alanı `locked`).
- **mAP yalnızca build 1'de** (protokol); 3 build'in mAP'i ölçülmedi, final yapılandırma ayrımı yapılmadı.
- **1920 mAP** yalnızca `fp8-full` ve `fp8-fp16` için (görevin kuralı); `fp8-full-coord` 640'ta 1 puanı çok aştığı için ölçülmedi.
- **İki build satırı "invalid" yapıldı:** `FP8_dfine-m_fp8_tf32-on-fp8-full-coord-b1_trt-build_20261219-205701` (build sırasında repoda commit'lenmemiş bir `logs/` klasörü vardı, `repo_commit` "-dirty") ve `...fp8-full-b1_trt-build_20261219-205802` (commit'lenmemiş bir taslak script). Motor farkı yok, ama kayıt temiz olmadığı için ikisi de yeniden build edildi; satırlar silinmedi, `note`'larında neden yazılı. Bu iki engine hiçbir tabloda kullanılmadı.
- **Yöntem notları:** `fp8_mix.py` ModelOpt'un kendi çıktısı olmayan, düzenlenmiş modeller üretiyor (D2'nin `d2_derive.py` yaklaşımının FP8+INT8 uzantısı).

## 5. Beklenmeyen durumlar

- **FP8 hızı beklenenden zayıf.** 640 batch 1'de FP8 engine'leri plain model-only'de FP16'dan yavaş (build aralıkları `fp8-full` ve `fp8-fp16`'da FP16'nınkiyle örtüşmüyor, `fp8-full-coord`'da hafifçe örtüşüyor, tablo 2.2), graph'lı FP16'dan hızlı. Olası neden: kernel başlatma maliyeti (bölüm 3, çıkarım). Doğrulama: Nsight Systems veya graph'lı/graph'sız farkının layer sayısıyla ilişkisini bir batch 8 turuyla ölçmek.
- **Koordinat aritmetiği FP8 olunca doğruluk çöküyor** (14,5 puan; ONNX Runtime ile aynı sayı, yani quantization'ın kendisi). Beklenen yönde (INT8'de 3,42 puandı), ama FP8'de daha da kötü.
- **FP8 kaybı backbone'dan** (2.5), attention'dan değil. Attention FP8'e hiçbir bedel ödetmiyor.
- **IProfiler blok toplamları tutarsız:** 640'ta `fp8-full` için toplam 8,007 ms, `fp8-fp16` için 5,736 ms, oysa model-only süreleri birbirine yakın (2,895 ve 2,926 ms). IProfiler layer layer çalıştırdığı için toplam latency değildir (D2'de de böyleydi), ama bu fark açıklanamadı; blok tablosunu rapora almadım. Ham satırlar `results/FP8_profile.jsonl`'da.
- **1920 turunda iki tekrarda birer saat örneği 15 MHz toleransının dışına çıkmış** (2.2).
- **WSL çökmesi yok;** her uzun adım öncesi C: boş alanı 112 GB'ın üstündeydi. Yarım kalan koşu yok.

## 6. Çözülemeyen hatalar

**FP8 ve INT8'in aynı ağda build'i (`fp8-int8`, `fp8-int8-fp16`).** Her ikisi için 3'er build denendi (11.5.0.63), hepsi "build failed". Tam hata çıktısı (`results/logs/fp8-int8_b1_fail.log`, `results/FP8_build_failures.json`):

```
[TRT] [E] IBuilder::buildSerializedNetwork: Error Code 9: API Usage Error (INT8 and FP8 mixed precision is allowed only when building network with kSTRONGLY_TYPED mode on Blackwell+ platforms. In buildEngine at /_src/optimizer/builder/engineBuilder.cpp:2628)
```

Aynı ONNX dosyası TensorRT 10.16.1.11'de strongly typed bayrağıyla denendi, aynı hata (`engineBuilder.cpp:2739`). Ağ zaten strongly typed; sınır GPU mimarisinde (RTX 4080 Ada, sm89). İkinci denemeden sonra sıradaki işe geçildi; işi basitleştirmedim (iki ayrı engine'e bölme protokolü değiştirir, bölüm 7). Q/DQ modelleri duruyor (`engines/FP8_onnx/dfine-m_fp8-int8.onnx`, `...fp8-int8-fp16.onnx`); ONNX Runtime'da çalışıyorlar (2.3).

## 7. Taylan'ın kararını bekleyen sorular

1. **FP8+INT8 karışımları ne olsun?** (a) Bırakılsın, yazıda "RTX 4080'de TensorRT kabul etmiyor, Blackwell gerekir" denir, ONNX Runtime sayıları (0,5120 ve 0,5197) yalnızca simülasyon olarak anılır (önerim). (b) İki engine'e bölünmüş (backbone FP8, encoder ve decoder INT8) boru hattı: ek kopya ve ikinci engine çağrısı getirdiği için ölçüm yöntemi değişir, onayın gerekir. (c) Blackwell bir makinede tekrar.
2. **Yazıda 1920 için hangisi?** `fp8-fp16`, INT8 D2 final'a göre doğruluğu 0,9 puan geri veriyor (0,5131 ve 0,5041) ama 1920'de INT8'den model-only %8,3, graph'lıda %14,4 yavaş; FP16'dan %15,7 ve %16,8 hızlı. Bu bir doğruluk/hız takası, hangisinin öne çıkacağı senin kararın.
3. **Batch > 1'de FP8 ölçülsün mü?** INT8'in kazancı batch ile büyüdü (D2: %5,5 → %15,2); FP8 için bilmiyoruz, 640 batch 1'de FP8 kazanç göstermiyor. İstenmedi, ölçülmedi.
4. **`feature/fp8` master'a merge edilsin mi?** Fazın sonuçları bu branch'te, master'a dokunulmadı.

## 8. Branch ve commit durumu

Branch `feature/fp8`, worktree `~/projects/dfine-tq-worktrees/fp8`, master'ın `76b4cb1` commit'inden açıldı. Commit'ler hafta sonu olduğu için atıldı (bekleyen yok). Push yok, uzak repoya dokunulmadı, master'a dokunulmadı; branch merge'e hazır, onayını bekliyor. Yeni script'ler: `fp8_quantize.py`, `fp8_mix.py`, `fp8_run.py`, `fp8_layers.py`, `fp8_report.py`, `fp8_trt10_try.py`. Ortak dosyalara (CLAUDE.md, protocol.md, common.py, pipeline.py, latency.py, eval_coco.py) dokunulmadı.

**Büyük ve yeniden üretilebilir dosyalar** (silinmedi; sonuçlar için hepsi gerekli değil):

| Yol | Boyut | Üreten | Sonuçlar için gerekli mi |
|---|---:|---|---|
| `engines/FP8_*.engine` (22 dosya) | 2,8 GB | `fp8_run.py build` | Evet (tablolardaki build'ler); yeniden build 30 s/adet |
| `engines/FP8_onnx/*.onnx` (8 dosya) | 472 MB | `fp8_quantize.py`, `fp8_mix.py` | Evet (build'lerin girdisi) |
| `data/detections/FP8_*.json` | 2,1 GB | `eval_coco.py`, `d2_diag.py` | Hayır (mAP satırlarında), yeniden üretilebilir |
| `results/timings/` | 127 MB (tüm fazlar) | `latency.py` | Satırların ham zamanları |

## 9. Sonraki faz için öneri

1. Karar 1 ve 2'ye göre yazı: FP8 için "doğruluğu koruyan, hızı INT8'in altında bir seçenek" anlatısı; mixed için Blackwell notu.
2. İstenirse batch 4 ve 8'de `fp8-fp16` ve INT8 D2 final (3 build, aynı yöntem): FP8'in hız dezavantajı küçük batch'te kernel başlatma kaynaklıysa orada kapanabilir. Bu bir tahmin, ölçülmeli.
3. Backbone'un FP8 duyarlılığı için tek bir ek deney: backbone'un yalnızca bir kısmı FP8 (örneğin yalnızca stage 3), ONNX Runtime'da hızlı taranabilir (3–4 dakika/model).
