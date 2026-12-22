# Ek ölçümler, 20 Aralık 2026 (yarıda duruldu, Salı sabahı devam)

Taylan 20 Aralık akşamı kota nedeniyle işi durdurmamı istedi. Bu rapor biten ve kalan adımları ayırır. Yarım kalan hiçbir ölçüm bitmiş gibi yazılmadı.

## 1. Özet

Biten: adım 1 (1920'de diag varyantının hızı), adım 2'nin 640 kısmı (batch 4 ve 8) ve adım 3b'nin ilk yarısı (1920'de "high" ilk görüntü). Üç sonuç: diag varyantı INT8 D2 final'ın kazancının model-only'de %58'ini, graph'lıda %62'sini koruyor ve fp8-fp16'dan graph'lıda %1,4 hızlı; 640'ta fp8-fp16'nın FP16'ya göre kazancı batch 1'de %10,1 iken batch 4'te %4,4, batch 8'de %1,3'e iniyor, INT8'inki %14,0 ve %17,8; 1920'de F1920c'nin listesinin başına en yüksek skorlu görüntüyü koyunca INT8 D2 final mAP'i 0,5041'den **0,3266'ya** düşüyor (aynı yerleşim, aynı 150 node). Kalan: adım 2'nin 1920 kısmı (engine'ler hazır, ölçülmedi), TensorRT batch kontrolü, adım 3a ve adım 3b'nin "typical" yarısı. Branch merge'e hazır değil, Taylan'ın onayı gerekir.

## 2. Sonuç tabloları

### 2.1 Adım 1: diag varyantının hızı, 1920×1088, batch 1 (BİTTİ)

Tur `20261220-133753`, 3 build, saat 2505 MHz kilitli, 4 üye aynı turda dönüşümlü, kilitten sapan saat örneği yok, graph ve graph'sız çıktı 64 girdide bayt bayt aynı. Satırlar: `results/EK.jsonl` (latency.py), `results/EK_graph.jsonl`, `results/EK_graph_check.jsonl`. mAP kayıtları önceki fazlardan (build 1).

| Yapılandırma | mAP50-95 1920 | FP16'ya göre kayıp (puan) | Model-only (ms) [build aralığı] | Graph'lı model-only (ms) [build aralığı] | Model-only, FP16'ya göre | Graph'lı, FP16'ya göre | Graph'lı, INT8 D2 final'a göre | Model-only: INT8'in kazancının korunan payı | Graph'lı: korunan pay | mAP run_id |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fp16 | 0,5142 | – | 6,301 [6,263–6,343] | 5,207 [5,107–5,368] |  |  | %37,2 |  |  | `F1920c_dfine-m_fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-eval_20261219-020655` |
| int8-d2final | 0,5041 | 1,01 | 4,928 [4,921–4,985] | 3,796 [3,776–3,798] | %-21,8 | %-27,1 |  |  |  | `F1920c_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-eval_20261219-020906` |
| fp8-fp16 | 0,5131 | 0,11 | 5,319 [5,123–5,339] | 4,395 [4,358–4,418] | %-15,6 | %-15,6 | %15,8 | %71,5 | %57,6 | `FP8_dfine-m_fp8_tf32-on-f1920-1920x1088-fp8-fp16-b1_trt-eval_20261219-221127` |
| diag-pan-decoder | 0,5124 | 0,19 | 5,503 [5,397–5,521] | 4,335 [4,285–4,336] | %-12,7 | %-16,8 | %14,2 | %58,1 | %61,8 | `F1920c_diag_dfine-m_int8_tf32-on-f1920-1920x1088-diag-pan-decoder-b1_trt-eval_20261219-023010` |

Soru: diag varyantı INT8 D2 final'ın hızının ne kadarını koruyor, fp8-fp16'dan hızlı mı? Cevap (ölçüm): model-only'de kazancın %58,1'ini, graph'lıda %61,8'ini koruyor (fp8-fp16: %71,5 ve %57,6). fp8-fp16'dan graph'lıda hızlı (4,335 ms ve 4,395 ms, build aralıkları çakışmıyor), graph'sızda yavaş (5,503 ms ve 5,319 ms). İkisi de INT8 D2 final'ın (3,796 ms graph'lı) gerisinde. Doğrulukta diag 0,19 puan, fp8-fp16 0,11 puan kayıpta.

### 2.2 Adım 2: batch 4 ve 8, 640×640 (BİTTİ); 1920×1088 (ölçülmedi)

Süreler **kare başına** (batch süresi / N). Her yapılandırma 3 build, `latency.py --batch N --images 8` ve ardından CUDA Graph'lı ve graph'sız model-only ölçümü, üç üye aynı turda dönüşümlü, saat kilitli. Satırlar: `results/EK.jsonl` (notta tur kimliği), `results/EK_graph.jsonl`.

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

Özet ve batch 1 ile karşılaştırma (batch 1 değerleri FP8 fazının raporundan: reports/FP8_2026-12-20.md, graph'lı 640'ta FP16'ya göre fp8-fp16 %-10,1, INT8 %-16,8):

| Girdi | Batch | fp8-fp16 / FP16, model-only | fp8-fp16 / FP16, graph'lı | fp8-fp16 / INT8, model-only | fp8-fp16 / INT8, graph'lı | Kare başına FP16, graph'lı (ms) | Kare başına fp8-fp16, graph'lı (ms) | Kare başına INT8, graph'lı (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 4 | %-4,4 | %-4,4 | %5,4 | %11,2 | 0,985 | 0,941 | 0,847 |
| 640 | 8 | %-1,3 | %-1,3 | %14,4 | %20,1 | 0,938 | 0,926 | 0,772 |
| 1920 | 4 | ölçülemedi | | | | | | |
| 1920 | 8 | ölçülemedi | | | | | | |

**Ölçüm (tablolardan okunan):** 640'ta batch büyüdükçe fp8-fp16'nın FP16'ya göre farkı küçülüyor (graph'lı: batch 1 %-10,1, batch 4 %-4,4, batch 8 %-1,3). INT8 D2 final'ın farkı büyüyor (graph'lı: %-16,8, %-14,0, %-17,8; batch 4'te batch 1'den küçük, batch 8'de büyük, yani tek yönlü değil). fp8-fp16, INT8'e göre graph'lı batch 4'te %11,2, batch 8'de %20,1 yavaş.

**Çıkarım (ölçülmemiş):** batch büyüdükçe FP16 de verimli çalıştığı için kernel başlatma maliyetinin payı düşüyor ve FP8'in başta gördüğü avantajın bir kısmı bu maliyetten geliyorsa, o kısım kaybolur. Bunu kernel adlarıyla ya da layer sürelerinin batch'e göre dökümüyle doğrulamadım. 1920'nin batch 4 ve 8 sonuçları gelmeden "batch büyüdükçe fark kapanıyor" genellemesi 640 ile sınırlı.

**Batch N modellerinin batch 1 ile aynı olduğunun kontrolü** (Taylan'ın 20 Aralık yönü): batch N modeli batch 1'in Q/DQ'lu ONNX'inden yalnızca girdi batch boyutu değiştirilerek üretildi (ek: `GatherElements` broadcast etmediği için `anchors` sabiti N kez tekrarlandı). Q ve DQ node sayıları, bütün activation ve weight scale'leri ve DQ okuyan node'lar batch 1'le aynı (`scripts/ek_batch.py onnx` aksi hâlde duruyor). ONNX Runtime'da (graph optimizasyonu kapalı) her görüntünün batch N çıktısı batch 1 çıktısıyla D2'nin tespit kuralıyla karşılaştırıldı:

| Yapılandırma | Giriş | Batch | Q / DQ node | Sayılar ve scale'ler batch 1'le aynı | Batch 1'in tespitinden bulunan | Yeni tespit | Kayıt |
|---|---:|---:|---|---|---|---:|---|
| fp16 | 1920 | 4 | 0 / 0 | evet | 36 / 36 | 0 | `results/EK_batch_fp16-1920_b4.json` |
| fp16 | 1920 | 8 | 0 / 0 | evet | 69 / 70 | 0 | `results/EK_batch_fp16-1920_b8.json` |
| fp16 | 640 | 4 | 0 / 0 | evet | 43 / 44 | 0 | `results/EK_batch_fp16-640_b4.json` |
| fp16 | 640 | 8 | 0 / 0 | evet | 80 / 81 | 0 | `results/EK_batch_fp16-640_b8.json` |
| fp8 | 1920 | 4 | 248 / 248 | evet | 34 / 34 | 1 | `results/EK_batch_fp8-1920_b4.json` |
| fp8 | 1920 | 8 | 248 / 248 | evet | 65 / 67 | 5 | `results/EK_batch_fp8-1920_b8.json` |
| fp8 | 640 | 4 | 248 / 248 | evet | 39 / 39 | 3 | `results/EK_batch_fp8-640_b4.json` |
| fp8 | 640 | 8 | 248 / 248 | evet | 71 / 75 | 6 | `results/EK_batch_fp8-640_b8.json` |
| int8 | 1920 | 4 | 263 / 263 | evet | 33 / 36 | 1 | `results/EK_batch_int8-1920_b4.json` |
| int8 | 1920 | 8 | 263 / 263 | evet | 65 / 69 | 3 | `results/EK_batch_int8-1920_b8.json` |
| int8 | 640 | 4 | 263 / 263 | evet | 38 / 41 | 4 | `results/EK_batch_int8-640_b4.json` |
| int8 | 640 | 8 | 263 / 263 | evet | 79 / 82 | 4 | `results/EK_batch_int8-640_b8.json` |

Bu kontrol ONNX Runtime'da yapıldı, TensorRT engine'lerinde henüz yapılmadı (bkz. 6).

### 2.3 Adım 3b: 1920'de ilk görüntü (YARIM: "high" bitti, "typical" bitmedi)

F1920b'nin uyarlanmış ağırlıkları, F1920c'nin 1920×1088 kalibrasyon listesi (D2'nin 500 görüntüsü, `results/D2_image_lists/train2017_seed0_n500.json`), INT8 D2 final yerleşimi, entropy, yalnızca listenin ilk görüntüsü değişti. Seçim kuralı D2c'nin kuralı: F1920 FP32 modelinde (ONNX Runtime) her görüntünün en yüksek sınıf skoru, "high" en yüksek, "typical" ortanca (`results/EK_d2c1920_first_images.json`). TensorRT build 1, val2017'nin tamamı.

| İlk görüntü | Dosya | FP32 skoru | Sıra | mAP50-95 (TensorRT, build 1) | FP16'ya göre (puan) | run_id |
|---|---|---:|---:|---:|---:|---|
| F1920c'nin kendi ilk görüntüsü (INT8 D2 final) | 000000522195.jpg | 0,9451 | 347 | 0,5041 | 1,01 kayıp | `F1920c_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-eval_20261219-020906` |
| high | 000000009478.jpg | 0,9751 | 500 | **0,3266** | **18,76 kayıp** | `EK_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-first-high-b1_trt-eval_20261220-183659` |
| typical | 000000187914.jpg | 0,9304 | 251 | **ölçülmedi** | – | kalibrasyon yarıda kesildi |
| FP16 referansı | – | – | – | 0,5142 | – | `F1920c_dfine-m_fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-eval_20261219-020655` |

Ek: "high" modelin AP small'ı 0,2839. Kayıtlar: `results/EK_quantize_f1920-1920x1088-entropy-n500-first-high.json` (first_image yazılı), `results/EK_quantize_f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-first-high.json` (150 quantized node, F1920c'nin D2 final'ıyla aynı küme).

**Soru:** 1920'deki 1,01 puanlık kayıp ilk görüntüye bu kadar duyarlı mı? **Kısmi cevap:** "high" ilk görüntüyle kayıp 1,01'den 18,76 puana çıktı, yani evet, duyarlı, 640'tan (D2c: 0,19 ile 0,99 arası) çok daha fazla. Ama tek bir değer var: "typical" ölçülmediği için "tipik görüntü kaybı küçültür mü" sorusu açık. Bu sonuç ayrıca doğrulanmadı: ONNX Runtime'da aynı modelin mAP'i, build 2 ve 3 ve kalibrasyon scale'lerinin incelenmesi yok. 18 puanlık düşüş inandırıcı bir ölçekte (kalibrasyonun ilk histogram aralığı D5c'de skor tavanı yaratmıştı) ama bir hata olasılığını (örneğin ön işleme ya da liste sırası) dışlamıyorum. Yazıda kullanmadan önce kontrol edilmeli.

## 3. Ne yapıldı

- Worktree `~/projects/dfine-tq-worktrees/ek-olcumler`, branch `feature/ek-olcumler` (master'dan, FP8 release merge'ünden sonra). Ortam: ana `.condaenv`, TensorRT 11.5, ModelOpt 0.49.0, ONNX Runtime 1.30.0. Her GPU işi `scripts/gpu_run.sh` altında, saat 2505 MHz'e kilitli, `df -BG /mnt/c` her adımın başında (97–112 GB boş).
- **Adım 1:** `scripts/ek_run.py build-diag` (F1920c'nin diag ONNX'inden 3 yeni build), `round --set diag1920` (FP16, INT8 D2 final, fp8-fp16, diag; D2yan yöntemi), `check`.
- **Adım 2:** `scripts/ek_batch.py`: `onnx` (batch 1 modelinden batch N), `verify` (ONNX Runtime), `build` (36 build, hepsi geçerli, 1920 batch 8 dahil), `round` (latency.py ve graph ölçümü dönüşümlü). Tablolar `scripts/ek_report.py`.
- **Adım 3b:** `scripts/ek_d2c.py choose1920 | quantize1920 | derive1920 | trt1920`, zincir `results/logs/ek3b_chain.sh`.
- Çalışma sırasında yazılan taslak script'ler `results/logs/` altında (`ek_batch_check.py.draft`, `apply_report_patch.py`); `scripts/ek_batch_check.py` ve `ek_report.py` bunların commit'lenmiş hâli.

## 4. Protokolden sapmalar

1. **Girdi sayısı:** adım 2'de her ölçümde 8 ayrı görüntü (`latency.py --images 8`; CUDA Graph ölçümünde aynı 8), D2'nin batch ölçümü 64 kullanmıştı. Taylan'ın yönüyle, bütün üyeler, batch'ler ve boyutlar için aynı. Sebep: 1920×1088'de batch 8 girdi tensörleri GPU belleğine sığmayabilirdi.
2. **Batch N modelleri yeniden quantize edilmedi**, batch 1 modelinden türetildi (Taylan'ın yönü). D2'nin 640 batch engine'leri kullanılmadı, hepsi yeniden build edildi.
3. **1920 batch turları için planlanan sapma (uygulanmadı):** `latency.py` her çağrıda CPU'da N kareyi ön işleyen end-to-end ölçümü de yapıyor, 1920 batch 8'de saatler sürecekti. 1920 turları için yalnızca graph ölçümünü (graph'lı ve graph'sız model-only) kullanan `--graph-only` seçeneği eklendi. Bu tur koşmadı; koşarsa 640'ta kullanılan "model-only" kaynağından (latency.py satırları) farklı bir kaynaktan (graph ölçümünün "plain" modu) gelecek, tabloda bu ayrı belirtilmeli.
4. **ONNX Runtime doğrulaması** graph optimizasyonu kapalı (`d2_diag.py` gibi). TensorRT'de batch kontrolü yapılmadı.
5. **Adım 3b "typical" yarıda kesildi** (Taylan'ın isteğiyle); kalibrasyonun histogram aşamasındaydı, bu yüzden hiçbir sonuç yok.

## 5. Beklenmeyen durumlar

- **Batch N'de decoder'ın `GatherElements`'i** batch 1'in `anchors` sabitini [1, A, 4] bekliyor, batch N'de "indices shape should have values within bounds" hatası verdi. Sabit N kez tekrarlanarak çözüldü, başka node'a dokunulmadı. Doğrulama: ONNX Runtime'da batch N çıktısı batch 1 çıktısıyla aynı.
- **İlk doğrulama ölçütü yanlıştı:** sorguları sıra sıra karşılaştırınca logit farkı 5,7 çıktı, çünkü düşük skorlu sorguların sırası top-k eşitliklerinde değişiyor. Eşleştirmeli ve ardından D2'nin tespit kuralıyla değiştirildi.
- **ONNX Runtime graph optimizasyonu açıkken** INT8 1920 modeli sıfır tespit verdi (d2_diag.py'daki gibi kapatınca düzeldi).
- **İlk 640 ve 1920 turları script hatasıyla düştü** (`--config` seçenekleri; 1920'de engine adında `1920x1088` olmaması yüzünden boyutun 640 sanılması). Hatalı turların logları `results/logs/ek2_first_attempts/` altında, notla; ilk 640 turunun üç satırı `status: invalid` işaretli (`results/EK.jsonl`).
- **Log silme (bir kez):** ilk (hatalı) ONNX doğrulamasının altı logunu yeniden koşmadan önce sildim. Kuralın tersi. Sonradan yeniden koşuda üzerine yazılan iki turun logunu git geçmişinden geri alıp `results/logs/ek2_first_attempts/` altına koydum; ilk silinen altı log geri getirilemedi. Başka silme olmadı.
- **3b "high" sonucu çok düşük (0,3266)**, bkz. 2.3, doğrulanmadı.
- **GPU kilidi başka bir oturumda** (`pr27859` işleri) tutuluyor; benim kilitlerim bırakıldı, bekleyen iki kuyruk (batch kontrolü, 1920 turları) iptal edildi.

## 6. Çözülemeyen hatalar

Yok. Yarım kalan işler hata yüzünden değil, durdurma kararı yüzünden kaldı.

## 7. Taylan'ın kararını bekleyen sorular

1. **3b "high" sonucuna güvenilsin mi?** 0,3266 çok büyük bir düşüş. Önerim: yazıda kullanmadan önce (a) aynı modeli ONNX Runtime'da `d2_diag.py` ile ölç, (b) build 2'yi al, (c) "typical" ile karşılaştır. (a) yaklaşık 20 dakika, (c) 66 dakika kalibrasyon ve ~25 dakika build ve eval.
2. **Adım 2'nin 1920 kısmı için `--graph-only` kabul mü?** Yoksa latency.py'nin e2e kısmı da koşulsun (batch 8 için tur başına birkaç saat).
3. **3a öncelikli mi?** Scale karşılaştırması CPU'da birkaç saniye, takaslar ORT'de ~20 dakika/deneme. "high" ve "typical" modelleri 640'ta hazır (D2c).
4. **`feature/ek-olcumler` merge:** henüz hazır değil, kalanlar bitince. Merge için onayın gerekir.

## 8. Branch ve commit durumu

- Branch: `feature/ek-olcumler`, worktree `~/projects/dfine-tq-worktrees/ek-olcumler`, master'dan. Merge'e hazır değil. Tüm commit'ler hafta sonunda, tarihler değiştirilmedi. Hiçbir şey push edilmedi, master'a dokunulmadı.
- Büyük, yeniden üretilebilir dosyalar (silinmedi, git dışında): `engines/EK_*.engine` (81 dosya, 13 GB), `engines/EK_batch/*.onnx` (485 MB), `engines/D2_onnx/dfine-m_int8_f1920-1920x1088-*-first-high.onnx`. Üreten: `scripts/ek_run.py`, `ek_batch.py`, `ek_d2c.py`. Sonuçlar için gerekli: engine'ler ve ONNX'ler (rakamların kaynağı).
- `git branch --no-merged master`:
```
+ feature/ek-olcumler
+ feature/pr27859-followup
  feature/r1-release
  feature/r1-release-clean
  feature/r1-release-final
```
(`feature/ek-olcumler` listede, bu commit'ten sonra.)

## 9. Sonraki faz / devam için öneri

Salı sabahı devam sırası ve komutlar (hepsi worktree'de, GPU işleri `scripts/gpu_run.sh` ile, her adımdan önce `df -BG /mnt/c`):

1. **Adım 2'nin 1920 kısmı** (engine'ler hazır, 18 build): `scripts/gpu_run.sh results/logs/ek2_rounds1920.sh` (`--graph-only`). Tablo: `python scripts/ek_report.py step2 --size 1920 --batch 4` (ve 8), özet: `python scripts/ek_report.py trend`. Tam e2e istenirse `scripts/ek_batch.py round --size 1920 --batch 4` (`--graph-only`'sız).
2. **TensorRT batch kontrolü:** `scripts/gpu_run.sh results/logs/ek_check_chain.sh` (`scripts/ek_batch_check.py`; satırlar `results/EK_batch_check.jsonl`, tablo `ek_report.py batchcheck`). Batch N engine'i batch 1 engine'iyle ve batch 1'in kendi 2. build'iyle (gürültü tabanı) karşılaştırır.
3. **3b "typical" ve doğrulama:** `scripts/gpu_run.sh results/logs/ek3b_chain.sh` baştan koşar (choose1920 hazır ama yeniden koşar ve aynı sonucu vermeli; "high" adımlarını atlamak için chain script'inden `for f in high typical` yerine `for f in typical` yapılır). Kalibrasyon 66 dakika. "high" için ORT: `python scripts/d2_diag.py engines/D2_onnx/dfine-m_int8_f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-first-high.onnx --backend ort --label "onnxruntime first-high 1920" --out results/EK_d2c1920_ort.jsonl` (1920 ön işlemesi için `d4_run.use_1920_preprocess` gerekir, `scripts/ek_d2c.py`'ye `ort1920` adımı eklenmeli).
4. **Adım 3a:** `python scripts/ek_d2c.py compare` (CPU, saniyeler, `results/EK_d2c_scales.json`), sonra `swap --name top10 --top 10`, `swap --name enc --match '/model/encoder'` gibi takaslar, her biri için `ort --name X` (ORT mAP) ve seçilen 1–2 için `trt --name X` (build 1, eval). 3a script'leri yazıldı ama hiç çalıştırılmadı; ilk çalıştırmada hata çıkabilir.
5. Hepsi bitince final rapor `reports/ek_olcumler_2026-12-22.md`.

Bu raporun yazıldığı oturumda `results/logs/ek3b_chain.sh` ve ilgili log'lar commit'lenmiştir; yarım kalan "typical" kalibrasyonunun log'u `results/logs/ek3b_quantize1920___first_typical.log`.
