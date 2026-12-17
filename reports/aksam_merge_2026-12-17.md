# Akşam commit'leri, merge'ler ve master'a geçiş, 17 Aralık 2026

## 1. Özet

**Ağaç master'da, temiz.** Ana klasör `~/projects/dfine-tensorrt-quantization` artık `master`'da (`981d27d`) ve `git status` boş. Oturum 2 D2-yan'ı ana klasörde koşabilir.

- Commit'ler 19:01'de (Europe/Istanbul) başladı, ilk commit 19:01:08'de atıldı.
- Beş faz branch'i master'a `--no-ff` ile merge edildi, hiçbirinde conflict çıkmadı: D2/D2b, D4/D4b, D5a, D5 ortak script'ler ve NV.
- `feature/d5-yolo26-trt` açık kaldı.
- Push yapılmadı, remote'a dokunulmadı.

## 2. Commit'ler

Bütün commit'ler `569a022`'den (D1b merge'ü) açılan geçici worktree'lerde atıldı. Dosyalar ana ağaçtan kopyalandı.

| Branch | Commit | Mesaj | Dosya |
|---|---|---|---:|
| feature/d2-int8-ptq | f046dea | D2: add ModelOpt INT8 PTQ, engine and report scripts | 5 |
| | 46cf57c | D2: add calibration grid results | 32 |
| | 84371e5 | D2: add diagnosis of the fused INT8 attention and a minimal repro | 15 |
| | 7faffd4 | D2: add block by block INT8 steps | 316 |
| | dc67cc9 | D2: add batch 4 and 8 measurements | 260 |
| | 6cc3d3a | D2: add phase report | 3 |
| | e9b291e | D2b: add 1920x1088 reference runs for FP32, FP16 and INT8 | 71 |
| | 468d883 | D2b: add report | 1 |
| feature/d5a-yolo26-setup | 43fa054 | D5a: add YOLO26 environment and setup scripts | 6 |
| | 8284c02 | D5a: add YOLO26 baseline, export and license notes | 4 |
| | 059c6b4 | D5a: add baseline evaluation, results and report | 6 |
| | a99c339 | chore: ignore the TensorRT 10 environment | 1 |
| feature/d5-shared-eval | 19bdeea | D5: support YOLO26m in the shared evaluation and latency scripts | 4 |
| | 1bc89da | D5: record the calibration method in build_trt.py | 1 |
| | 5adcb55 | D5: add an output path option to compare_outputs.py | 1 |
| | 2ab2666 | D5: add the YOLO26 pre- and post-processing check | 3 |
| | cb802bb | D5: add regression and A/B checks of the shared scripts, results and report | 90 |
| | 3f70624 | D5: state per-model pre- and post-processing in the protocol | 1 |
| feature/d4-int8-b1 | b5c0eb3 | D4: add engine size and memory analysis | 3 |
| | b687d42 | D4: add variant, build, round and profile wrapper | 2 |
| | c8df3fd | D4: add partial backbone INT8 and level 5 runs | 404 |
| | ea82849 | D4: add table script and the phase report | 3 |
| | c75c6c3 | D4b: add encoder-noattn at 1920x1088 and the CUDA Graph latency variant | 2 |
| | 9470d31 | D4b: add runs | 117 |
| | 9cd19dd | D4b: add table script and the report | 2 |
| feature/nv-mha-repro | eea3201 | NV: add standalone reproducer of the fused attention layout bug | 12 |
| | cafbd83 | NV: add condition matrix, TensorRT 10 runs and Polygraphy check | 5 |
| | beba9f6 | NV: add issue draft, table script and report | 3 |
| feature/d5-yolo26-trt | 4174a7e | D5: add YOLO26m ONNX export and the D5 helpers | 5 |
| | 1141980 | D5: map Ultralytics' INT8 exclusions onto our ONNX model | 2 |
| | b74ba66 | D5: add calibration, FP16, INT8 and TensorRT run scripts and the plan | 8 |
| | 30a0c36 | D5: add calibration data records, FP16 conversion and the Ultralytics calibration timing trials | 11 |
| | ad2ca85 | D5: add preparation report | 1 |

Kontroller:

- **Kapsam:** commit script'i her dosyayı bir faza eşledi. Ana ağaçtaki 1271 commit'lenmemiş dosyanın hepsi tam bir commit'e girdi, açıkta dosya kalmadı.
- **İçerik:** her branch'in son hâlinde her dosya ana ağaçtaki dosyayla bayt bayt aynı. Tek bilinçli fark `.gitignore`'daki `.condaenv-trt10/` satırı.
- **`d4_profile_check.py`:**
  - D4 commit'i (`b687d42`) D4b öncesi sürümü içeriyor: sha256 `cfa6374c…`, Oturum 2'den alınan diff ile doğrulandı.
  - D4b commit'i (`c75c6c3`) `--file` sürümünü içeriyor, ana ağaçtakiyle aynı.
- **Commit saati:** script her commit'ten önce İstanbul saatini kontrol etti.
- **Hazırlanan dosyalar:** her commit'te stage edilen dosya listesi plandakiyle birebir karşılaştırıldı.

### `.condaenv-trt10/` kontrolü

- Ana ağaçtaki 9212 dosya, D5a'daki `chore` commit'i merge edilene kadar ignore edilmiyordu.
- Commit script'i `.condaenv` ile başlayan her yolu baştan aday listesinin dışında tuttu. Ayrıca stage edilen her listede bu klasörden dosya olmadığını kontrol etti.
- Merge'lerden önce her branch'te `git ls-tree` sayıldı: beş branch'te de `.condaenv` ile başlayan dosya sayısı 0.
- Master'a geçişten sonra klasör ignore ediliyor (`git status --ignored`: `!! .condaenv-trt10/`).

## 3. Merge'ler

Merge'ler `master`'ı açan geçici bir worktree'de yapıldı, sırayla ve `--no-ff` ile. Mesaj biçimi `569a022` ile aynı. D1b zaten master'daydı (`569a022`), atlandı.

| Merge commit | Mesaj |
|---|---|
| 31fdd31 | D2: merge feature/d2-int8-ptq into master |
| e768489 | D4: merge feature/d4-int8-b1 into master |
| 83c84a3 | D5a: merge feature/d5a-yolo26-setup into master |
| d3fdfe7 | D5: merge feature/d5-shared-eval into master |
| 981d27d | NV: merge feature/nv-mha-repro into master |

- Conflict çıkmadı.
- Merge edilen beş branch master'ın içinde olduğu doğrulandıktan sonra silindi.
- `feature/d5-yolo26-trt` silinmedi, açık kalıyor. `feature/d5-shared-eval`'in son commit'inden (`3f70624`) açıldı, yani master'daki D5 ortak script'lerini içeriyor. D2 ve D4 merge'lerini içermiyor: GPU koşularından önce D5 branch'ine master merge edilecek (rebase yok), çünkü `d5_derive.py` master'daki `d2_derive.py`'yi kullanıyor.

`git log --oneline --graph 569a022^..master` özeti:

```
*   981d27d NV: merge feature/nv-mha-repro into master
|\
| * beba9f6 .. eea3201   (3 NV commit'i)
* |   d3fdfe7 D5: merge feature/d5-shared-eval into master
|\ \
| * | 3f70624 .. 19bdeea (6 D5 commit'i)
* |   83c84a3 D5a: merge feature/d5a-yolo26-setup into master
|\ \
| * | a99c339 .. 43fa054 (3 D5a commit'i ve chore)
* |   e768489 D4: merge feature/d4-int8-b1 into master
|\ \
| * | 9cd19dd .. b5c0eb3 (4 D4 ve 3 D4b commit'i)
* |   31fdd31 D2: merge feature/d2-int8-ptq into master
|\ \
| * 468d883 .. f046dea   (6 D2 ve 2 D2b commit'i)
|/
* 569a022 D1b: merge feature/d1b-windows into master
```

master, `origin/master`'ın 33 commit önünde.

## 4. Ana klasörün master'a geçişi

Taylan'ın "geçişi yap" onayıyla, merge'lerden sonra yapıldı.

1. **Karşılaştırma:**
   - Ana ağaçtaki 1271 girişin 1270'i master'daki hâliyle bayt bayt aynı çıktı.
   - Tek fark `.gitignore`: master'da `.condaenv-trt10/` satırı var, ağaçta yoktu. Bu fark bekleniyordu.
   - Master'da olmayan dosya yok.
2. **Kaldırma:** aynı çıkan 1270 dosya silindi, `.gitignore` geri alındı (`git restore`). İçerikleri master'da duruyor.
3. **Geçiş:** `git switch master` sorunsuz oldu, HEAD `981d27d`.
4. **Kontrol:**
   - `git status --porcelain` boş.
   - 1270 dosyanın hepsi yerinde, eksik 0.
   - Ignore edilenler yerinde: `.condaenv/`, `.condaenv-yolo/`, `.condaenv-trt10/`, `data/`, `engines/`, `third_party/` (`third_party/D-FINE` ile), `.gpu.lock`, `CLAUDE.md`.
   - `data/` altında calib, coco, d1b_images, d1b_outputs, d5a_yolo, detections, published, repo_eval ve weights var.
   - `.condaenv` içinde TensorRT 11.5.0.63 ve ModelOpt 0.49.0 import ediliyor.
5. **Fark:** fark çıkmadı, durmaya gerek olmadı.

Ek olarak, `feature/d5-shared-eval` worktree'sinin gerçek `data/detections` klasöründeki 3 regresyon tespit dosyası ana `data/detections`'a taşındı. Taşıma `mv -n` ile yapıldı ve aynı adla dosya yoktu. Dosyalar:

- `D5_shared_dfine-m_fp16_tf32-on-autocast_trt-eval_20261217-092623.json`
- `D5_shared_dfine-m_fp32_tf32-off_trt-eval_20261217-092753.json`
- `D5_shared_yolo26m_fp32_torch-eval_20261217-093012.json`

Bundan sonra o worktree ve geçici commit/merge worktree'leri kaldırıldı.

Şu an açık worktree'ler:

- `d5-yolo-trt`, branch `feature/d5-yolo26-trt`.
- `latency-cuda-graph`, branch `feature/latency-cuda-graph`, master'dan açıldı. Bu rapor da burada.

## 5. D-FINE ağırlığı içeren dosyalar

NV'nin `results/NV_mha_issue/from_D2_mha_repro/` klasörü, D2'nin `results/D2_mha_repro/` klasörünün birebir kopyası (sha256'lar aynı). İkisi de artık master'da. Yerel commit'ler; yayından önce ne olacağına ayrıca karar verilecek.

| Dosya (iki klasörde de) | Bayt | İçerik |
|---|---:|---|
| `int8_self_attention.onnx` | 137788 | D-FINE-M encoder'ının bir self-attention'ı. Initializer olarak value projeksiyonunun ağırlığı (256×256) ve bias'ı (256), INT8 scale ve zero point'ler. |
| `inputs.npz` | 566460 | Bir val2017 görüntüsünden hesaplanmış ara tensörler: query (8, 400, 32), key (8, 32, 400), value_in (400, 1, 256). |
| `result.json` | 18172 | Ölçüm sonuçları. |
| `run_repro.py` | 6883 | Tekrar script'i. |
| `README.md` | 2357 | Açıklama. |

- D2 kopyası `84371e5`'te, NV kopyası `eea3201`'de.
- NV'nin kendi tekrarındaki ONNX'ler rastgele ağırlıklı: `int8_self_attention_random.onnx` ve `fp16_attention_5node.onnx`.

## 6. Açık kalanlar

- **Bu rapor:** `feature/latency-cuda-graph` worktree'sinde, CUDA Graph raporuyla birlikte commit'lenecek. Ana ağaç temiz kalsın diye oraya yazıldı.
- **Eski branch'ler:** `feature/d0-setup`, `feature/d1-trt-fp16` ve `feature/d1b-windows` master'ın içinde ama yerelde duruyor. Bu akşamki listede olmadıkları için dokunmadım. CLAUDE.md'ye göre silinmeleri gerekiyor. `feature/d0-setup` origin'de de var. Silmemi istersen söyle.
- **D2-yan branch'i:** CLAUDE.md'ye göre D2-yan `feature/d2-implicit-trt10` branch'inde yürümeli. Oturum 2 ana klasörde branch değiştirmeyeceği için, istersen akşam commit'lerini yine ben o branch'e atarım.
