# D5 ortak script'leri: iki model desteği ve regresyon kontrolü

Tarih: 2026-12-17 · Branch: `feature/d5-shared-eval` (worktree `~/projects/dfine-tq-worktrees/d5-shared-eval`, master `569a022`'den) · Merge'e hazır

## 1. Özet

`pipeline.py`, `eval_coco.py` ve `latency.py` artık D-FINE-M'nin yanında YOLO26m'nin NMS'siz head'ini de değerlendirebiliyor. D2'nin ertelenen üç değişikliği de yapıldı. D1'in FP16 ve TF32 kapalı FP32 engine'leri yeni script'lerle birebir aynı sonucu veriyor: beş metrik de tespit dosyaları da byte byte aynı. YOLO yolu Ultralytics'in val'inden mAP50-95'te 0,0007 puan farklı.

İlk A/B ölçümü end-to-end'de %7,6'lık bir yavaşlama gösterdi. Nedeni bulundu: yeni kod görüntü boyutlarını backend çağrısından sonra GPU'ya yüklüyordu. Bu düzeltildi ve tekrarlanan A/B'de fark %1'in altında kaldı: model-only +%1,1, end-to-end -%0,4.

## 2. Sonuç tablosu

`python scripts/d5_shared_report.py --d5a <D5a.jsonl> --d1-detections <ana klasör>/data/detections` ile üretildi.

### D-FINE regresyonu: D1'in engine'leri, eski ve yeni script

| Engine | mAP50-95 önce | mAP50-95 sonra | Beş metrik aynı | Tespit dosyası aynı | run_id önce | run_id sonra |
|---|---:|---:|---|---|---|---|
| FP16 | 0,5223149045 | 0,5223149045 | evet | evet, byte byte | `D1_dfine-m_fp16_tf32-on-autocast_trt-eval_20261216-085134` | `D5_shared_dfine-m_fp16_tf32-on-autocast_trt-eval_20261217-092623` |
| FP32 | 0,5227866223 | 0,5227866223 | evet | evet, byte byte | `D1_dfine-m_fp32_tf32-off_trt-eval_20261216-084835` | `D5_shared_dfine-m_fp32_tf32-off_trt-eval_20261217-092753` |

### YOLO26m: ortak yol ve Ultralytics'in val'i

PyTorch FP32, NMS'siz head, 640×640, eval batch 16.

| YOLO26m PyTorch, NMS'siz, 640×640 | mAP50-95 | mAP50 | AP small | AP medium | AP large | run_id |
|---|---:|---:|---:|---:|---:|---|
| Ultralytics val (D5a) | 0,5251 | 0,6970 | 0,3580 | 0,5696 | 0,6861 | `D5a_yolo26m_fp32_torch-nmsfree-square_coco-eval_20261217-091943` |
| eval_coco.py + yolo_pipeline.py | 0,5251 | 0,6970 | 0,3579 | 0,5696 | 0,6861 | `D5_shared_yolo26m_fp32_torch-eval_20261217-093012` |
| Fark (puan) | -0,0007 | -0,0021 | -0,0096 | +0,0050 | -0,0010 | |

### Hız A/B: aynı oturum, kilitli 2505 MHz, D1'in FP16 engine'i

Her koşu 3 tekrar × 1000 çıkarım. Hücreler üç tekrarın medyanlarının ortancası, parantez içinde en küçük ve en büyük değer. Turların sırası A B, B A, A B. Hiçbir koşuda kilitli saatin dışında örnek yok.

**Oturum 1 (D5ab), düzeltmeden önce.** `feature/d5-shared-eval` satırları `status: invalid`:

| Tur | Script | Model-only (ms) | End-to-end (ms) | Bellek (MB) | Saat dışı örnek | run_id |
|---:|---|---:|---:|---:|---:|---|
| 1 | master | 2,806 (2,764-2,812) | 6,833 (6,732-6,846) | 154 | 0 | `D5ab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-101213` |
| 1 | feature/d5-shared-eval | 2,770 (2,765-2,783) | 7,422 (7,197-7,448) | 154 | 0 | `D5ab-shared_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-101316` |
| 2 | feature/d5-shared-eval | 2,780 (2,760-2,810) | 7,452 (7,308-7,514) | 154 | 0 | `D5ab-shared_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-101420` |
| 2 | master | 2,807 (2,768-2,810) | 6,872 (6,738-7,214) | 154 | 0 | `D5ab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-101524` |
| 3 | master | 2,787 (2,717-2,799) | 7,006 (6,973-7,103) | 154 | 0 | `D5ab-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-101626` |
| 3 | feature/d5-shared-eval | 2,782 (2,766-2,797) | 7,416 (7,328-7,445) | 154 | 0 | `D5ab-shared_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-101729` |

Model-only: master 2,800 ms, feature/d5-shared-eval 2,777 ms, fark -%0,8. End-to-end: master 6,904 ms, feature/d5-shared-eval 7,430 ms, fark **+%7,6** (üç turun ortalaması).

**Oturum 2 (D5ab2), düzeltmeden sonra:**

| Tur | Script | Model-only (ms) | End-to-end (ms) | Bellek (MB) | Saat dışı örnek | run_id |
|---:|---|---:|---:|---:|---:|---|
| 1 | master | 2,731 (2,651-2,792) | 7,176 (6,877-7,269) | 154 | 0 | `D5ab2-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-102208` |
| 1 | feature/d5-shared-eval | 2,805 (2,728-2,812) | 7,099 (6,938-7,167) | 154 | 0 | `D5ab2-shared_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-102311` |
| 2 | feature/d5-shared-eval | 2,798 (2,736-2,820) | 7,023 (6,833-7,061) | 154 | 0 | `D5ab2-shared_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-102415` |
| 2 | master | 2,773 (2,773-2,789) | 6,914 (6,900-6,935) | 154 | 0 | `D5ab2-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-102518` |
| 3 | master | 2,784 (2,748-2,793) | 7,013 (6,962-7,115) | 154 | 0 | `D5ab2-master_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-102620` |
| 3 | feature/d5-shared-eval | 2,778 (2,757-2,810) | 6,896 (6,818-7,009) | 154 | 0 | `D5ab2-shared_dfine-m_fp16_tf32-on-autocast_trt-latency_20261217-102722` |

Model-only: master 2,763 ms, feature/d5-shared-eval 2,793 ms, fark **+%1,1**. End-to-end: master 7,035 ms, feature/d5-shared-eval 7,006 ms, fark **-%0,4** (üç turun ortalaması).

Bellek iki tarafta da aynı (154 MB, birinci tekrar).

## 3. Ne yapıldı: değişen fonksiyonlar

### `scripts/pipeline.py`

- **`ModelSpec`, `MODELS`, `model_spec()`:** model tablosu. `dfine-m` ve `yolo26m` için çıktı adlarını, sınıf eşlemesini, skor eşiğini ve notu tutuyor. `--model` artık bu iki adla sınırlı.
- **`model_functions(spec, module)`:** bir modelin üç adımını tek biçimde veriyor:
  - `load(path)`,
  - `preprocess(image) -> (tensor, meta)`,
  - `postprocess(outputs, metas)`.

  D-FINE için `preprocess` ve `postprocess`, çağıran modülün adlarına çağrı anında bakıyor. Bu gerekli, çünkü `d2b_run.py` 1920×1088 için `eval_coco.preprocess` ve `latency.preprocess`'i değiştiriyor ve bu, değişiklikten sonra da çalışıyor (CPU'da denendi).
- **`TrtBackend` ve `OrtBackend`:** çıktı adlarını argüman olarak alıyor. Varsayılan D-FINE'ın `pred_logits` ve `pred_boxes`'u, bu yüzden D2 script'lerinin `TrtBackend(path)` çağrıları değişmiyor.
- **`engine_fields`:** `calib_method`'u engine'in sidecar dosyasından alıyor. Eski sidecar'larda bu alan yoksa boş kalıyor.
- **`make_backend`:** YOLO26m için `yolo_pipeline.TorchBackend`'i ya da çıktı adlarıyla `TrtBackend`'i kuruyor.
- **`--checkpoint`:** varsayılanı modele göre seçiliyor. `load_dfine(config, None)` D-FINE'ın checkpoint'ini kullanıyor, böylece `check_prepost.py` gibi eski çağrılar değişmiyor.

### `scripts/eval_coco.py`

- **`ValSet`:** modelin `load` ve `preprocess` adımlarını kullanıyor.
- **Döngü:** sınıf id'lerini ve skor eşiğini modelden alıyor. D-FINE'da eşik yok, YOLO26m'de 0,001.

### `scripts/latency.py`

- Görüntüler modelin `load` adımıyla okunuyor.
- Model-only tensörleri ve end-to-end adımı modelin fonksiyonlarını kullanıyor.
- Girdi ve meta, eskisi gibi backend çağrısından önce GPU'ya yükleniyor. Bölüm 5'te nedeni var.

### `scripts/build_trt.py`

- **`--calib-method`:** `check_calib_method`'dan geçiyor. INT8 için zorunlu, diğer precision'larda reddediliyor.
- **Kayıt:** değer build satırına ve sidecar'a yazılıyor. D2'nin kendi `Namespace`'iyle yaptığı `build()` çağrıları da değişmeden çalışıyor (alan yoksa boş kalıyor).

### `scripts/compare_outputs.py`

- **`--out`:** çıktı dosyası. Verilmezse eskisi gibi `results/compare_<name>.json`.

### Yeni dosyalar

- **`scripts/yolo_pipeline.py`:** Ultralytics 8.4.242'nin `rect=False` val adımları ve Ultralytics'in AutoBackend'iyle PyTorch backend'i. OpenCV yalnızca `.condaenv-yolo`'da olduğu için YOLO26m koşuları o ortamda yapılıyor, ana ortama paket eklenmedi.
- **`scripts/yolo_check_prepost.py`:** ön ve son işlemenin Ultralytics'le karşılaştırması.
- **`scripts/d5_shared_regression.sh`:** regresyon oturumu.
- **`scripts/d5_shared_ab.sh`:** A/B oturumu.
- **`scripts/d5_shared_report.py`:** bu raporun tabloları.
- **Ultralytics koruması:** `yolo_pipeline.TorchBackend` ve `yolo_check_prepost.py`, `d5a_env.sh`'nin ortam değişkenleri tanımlı değilse Ultralytics'i import etmeden duruyor.

### Kontroller

| Kontrol | GPU | Sonuç |
|---|---|---|
| D-FINE'ın `load` ve `preprocess` adımları eskisiyle aynı tensörü ve boyutu veriyor (renkli ve gri tonlu görüntü). `postprocess` aynı | yok | aynı |
| YOLO kutu ölçeklemesi, Ultralytics'in `ops.scale_boxes`'ıyla dört gerçek görüntü boyutunda (büyütülen 500 → 640 dahil) | yok | birebir aynı |
| YOLO ön işlemesi, Ultralytics'in val dataset'iyle 20 görüntüde: pikseller ve letterbox parametreleri | yok | fark yok |
| YOLO ön işlemesi, 5000 görüntünün tamamı (`results/yolo_check_prepost_pre.json`) | yok | 5000'in 5000'inde pikseller ve letterbox parametreleri aynı |
| YOLO tespitleri, bizim yol ve Ultralytics'in `predictions.json`'u, aynı görüntü ve sınıfta en yakın kutuyla eşlenmiş (`results/yolo_check_prepost_post.json`) | yok | güvenli tespitlerde (skor ≥ 0,3, 28.937 çift) kutu farkı medyan 0,003 px, en fazla 0,42 px; skor farkı %99,9'da 0,038, en fazla 0,199 |
| Regresyon oturumu (09:25–09:32) | tek kilit | bölüm 2 |
| A/B oturumları (ölçümler 10:12–10:18 ve 10:22–10:28) | her biri tek kilit | bölüm 2 |

## 4. Protokolden sapmalar

Yok. Ölçüm yöntemi değişmedi: D-FINE'ın model-only ve end-to-end adımları eskisiyle aynı sırada çalışıyor.

`docs/protocol.md`'ye dokunulmadı. Protokol modelden bağımsız yazılmış, ama "her precision aynı ön ve son işlemeyi kullanır" maddesi artık "her model kendi ön ve son işlemesini kullanır" anlamına geliyor. Bunu protokole bir cümleyle eklemek isteyip istemediğin bölüm 7'de.

## 5. Beklenmeyen durumlar

### İlk A/B'de end-to-end %7,6 yavaştı

- **Ne oldu:** model-only aynıydı, end-to-end yeni script'lerle 0,5 ms yavaştı.
- **Neden:** yeni `e2e()` adımı görüntü boyutlarını `decode(backend(x), torch.stack(metas).cuda())` biçiminde, backend çağrısından **sonra** GPU'ya yüklüyordu. Eskisi `sizes`'ı backend'den önce yüklüyordu. TensorRT asenkron çalıştığı için sonraki yükleme CPU'yu engine bitene kadar bekletiyor. Son işleme kernel'leri de ancak ondan sonra başlatılabiliyor.
- **Düzeltme:** girdi ve meta yine backend'den önce yükleniyor.
- **Doğrulama:** aynı yöntemle tekrarlanan A/B'de fark end-to-end'de -%0,4, model-only'de +%1,1.
- **İşaretlenen satırlar:** ilk oturumun 9 `feature/d5-shared-eval` satırı ve sabahki regresyondaki iki kısa hız kontrolünün 6 satırı düzeltmeden önceki kodla ölçüldü. Silinmedi, `invalid` diye işaretlendi ve nedeni nota yazıldı.

### Sabahki karşılaştırma bu farkı göstermemişti

- **Ne oldu:** regresyondaki kısa kontrol varsayılan saatte ve D1'in bir gün önceki ölçümüyle karşılaştırılmıştı. Model-only da %2–3 yavaş göründüğü için fark ayrıştırılamamıştı.
- **Sonuç:** aynı oturumda yapılan A/B ölçümü farkı görünür kıldı.

### YOLO tespitleri tek tek karşılaştırılınca bazı eşleşmeler kopuk

- **Ne oldu:** ilk eşleştirme, aynı görüntü ve sınıftaki tespitleri skor sırasıyla eşliyordu. Kutu farkının medyanı 0,005 piksel, ama %99'luk dilimi 322 piksel çıktı.
- **Neden:** skorları neredeyse eşit iki kutu iki koşu arasında yer değiştirince farklı nesneler eşleşiyordu.
- **En yakın kutuyla eşleştirme:** tüm çiftlerde kutu farkı medyan 0,005, %99'da 0,14, %99,9'da 0,45 piksel. Güvenli tespitlerde en fazla 0,42 piksel.
- **Kalan aykırılıklar:**
  - Tüm çiftlerde en büyük kutu farkı 619 piksel. Bunlar düşük skorlu tespitler, büyük olasılıkla bir tarafta eşi olmayan kutular (çıkarım).
  - Güvenli tespitlerde bir çiftin skor farkı 0,199, %99,9'da ise 0,038. Kutular bu kadar yakınken bu fark, aynı yerdeki iki yakın kutunun açgözlü eşleştirmede çapraz eşleşmesinden gelebilir (çıkarım, doğrulanmadı).
- **Tespit sayısı:** 52 fark var (552.705'e karşı 552.653), muhtemelen 0,001 eşiğinin kıyısındaki skorlar (çıkarım).
- **Önemi:** mAP farkı -0,0007 puan, asıl ölçüt bu.

### Ultralytics proje dışına yazdı

- **Ne oldu:** bir test komutunda `d5a_env.sh` yüklenmemişti ve Ultralytics `~/.config/Ultralytics/settings.json` dosyasını oluşturdu.
- **Düzeltme:** dosya ve o sırada oluşan klasör hemen silindi.
- **Önlem:** Ultralytics'i import eden script'ler artık değişkenler yoksa hiçbir şey import etmeden duruyor (bu branch'te ve D5a'da).

## 6. Çözülemeyen hatalar

Yok. İki CPU kontrolü D4 kilidi uzun süre tuttuğu için ancak 15:06'da çalışabildi, sonuçları bölüm 3'te.

## 7. Taylan'ın kararını bekleyen sorular

17 Aralık kararları:
- **Merge:** `feature/d5-shared-eval` bu akşam commit'lerden sonra master'a `--no-ff` ile merge edilecek.
- **Protokol:** cümle merge'ten önce aynı branch'e commit'lenecek.

Ana çalışma ağacının yeni script'lere geçişi: 5 adımlık sıra onaylandı (17 Aralık). Zamanlaması şöyle: D4b raporundan sonra, NV başlamadan önce ve yalnızca sen "geçişi yap" deyince. O zamana kadar ağaçta hiçbir şey kaldırılmayacak, branch değiştirilmeyecek. Sıra:
0. **D4b'yi commit'lemek:** D4b dosyaları (`D4b`/`d4b` önekli) geçici bir worktree'de kendi branch'ine commit'lenir.
1. **Kalan fazları commit'lemek:** henüz commit'lenmemiş başka bir faz dosyası varsa aynı yöntemle commit'lenir.
2. **Kopyaları denetlemek:** ana ağaçtaki commit'lenmemiş faz dosyaları (D2, D2b, D4, D4b, D5a) bir script'le, commit'lenen sürümlerle byte byte karşılaştırılır. Fark varsa durulur ve sana yazılır.
3. **Kopyaları kaldırmak:** fark yoksa bu kopyalar ana ağaçtan kaldırılır. Git, aynı adlı izlenmeyen dosyaların üzerine branch değiştirmeyi reddeder.
4. **Ağacı master'a almak:** onayladığın merge'lerden sonra ana ağaç `git switch master` ile master'a alınır. O andan sonra D-FINE işleri yeni ortak script'leri kullanır.
5. **Ortamı denetlemek:** NV'den önce `git status`'ün temiz olduğu ve `.condaenv` ile veri bağlarının yerinde olduğu kontrol edilir.

## 8. Branch ve commit durumu

Branch `feature/d5-shared-eval`, master `569a022`'den açıldı. Commit yok, bu akşam 19:00'dan sonra D2, D2b ve D5a commit'lerinin ardından atılacak. Sonra yalnızca bu branch master'a `--no-ff` ile merge edilecek (17 Aralık, "merge'le"):

| # | Mesaj | Dosyalar |
|---|---|---|
| 1 | `D5: support YOLO26m in the shared evaluation and latency scripts` | `scripts/pipeline.py`, `scripts/eval_coco.py`, `scripts/latency.py`, `scripts/yolo_pipeline.py` |
| 2 | `D5: record the calibration method in build_trt.py` | `scripts/build_trt.py` |
| 3 | `D5: add an output path option to compare_outputs.py` | `scripts/compare_outputs.py` |
| 4 | `D5: add the YOLO26 pre- and post-processing check` | `scripts/yolo_check_prepost.py`, `results/yolo_check_prepost_pre.json`, `results/yolo_check_prepost_post.json` |
| 5 | `D5: add regression and A/B checks of the shared scripts, results and report` | `scripts/d5_shared_regression.sh`, `scripts/d5_shared_ab.sh`, `scripts/d5_shared_report.py`, `results/D5_shared.jsonl`, `results/D5_shared_ab.jsonl`, `results/timings/D5_shared_*`, `results/timings/D5ab*`, `reports/D5_shared_eval_2026-12-17.md` |
| 6 | `D5: state per-model pre- and post-processing in the protocol` | `docs/protocol.md` |

- **1. commit:** `engine_fields`'ın `calib_method` değişikliğini de içeriyor, çünkü aynı dosyada.
- **Git dışında kalan:** worktree'nin `data/detections/` klasöründeki üç tespit dosyası. Merge'ten sonra ana klasörün `data/detections/` klasörüne taşınacak, worktree ancak ondan sonra kaldırılacak.
- **Master'ın geçici worktree'si:** A/B'de kullanılan `ab-master` kaldırıldı. Timing dosyaları bu branch'e kopyalandı ve kopyaların aynı olduğu kontrol edildi.

## 9. Sonraki faz için öneri

Onay gelirse D5'in GPU'suz hazırlığı:
- YOLO26m'nin NMS'siz head ile CPU'da ONNX export'u (opset 19, 1×3×640×640 ve 1×3×1088×1920).
- Ultralytics'in INT8 hariç tutma listesinin bizim ONNX'teki node adlarına eşlenmesi.
- D5 script'lerinin bu ortak yol üzerine yazılması.
