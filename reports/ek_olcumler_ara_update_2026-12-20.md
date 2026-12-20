# Ek ölçümler, ara update (20 Aralık 2026, 16:15)

Branch `feature/ek-olcumler` (master'dan, FP8 release merge'ünden sonra), worktree `~/projects/dfine-tq-worktrees/ek-olcumler`. Master'a merge yok, push yok. Commit'ler hafta sonu olduğu için serbest, hepsi yapıldı.

## Durum

| Adım | Durum |
|---|---|
| 1. Diag varyantının hızı (1920×1088) | **bitti** |
| 2. FP8 batch 4 ve 8 | modeller hazır ve doğrulandı, 36 build'in 34'ü bitti (hepsi geçerli, başarısız yok); **hız turları başlamadı** |
| 3a. D2c scale karşılaştırması ve takas (640) | script yazıldı, **çalıştırılmadı** (GPU/ORT turlarından sonra) |
| 3b. D2c ilk görüntü (1920) | script yazıldı, **çalıştırılmadı** |

## Adım 1 sonucu (bitti)

1920×1088, batch 1, 3 build, D2yan yöntemi, saat 2505 MHz kilitli, 4 üye aynı turda dönüşümlü (tur `20261220-133753`). Kilitten sapan saat örneği yok. Graph ile graph'sız çıktı 64 girdide bayt bayt aynı. Satırlar: `results/EK.jsonl`, `results/EK_graph.jsonl`, `results/EK_graph_check.jsonl`. Tablo ve run_id'ler `reports/ek_olcumler_ara_durum.md`'de.

| Yapılandırma | mAP 1920 | Kayıp (puan) | Model-only (ms) | Graph'lı (ms) | Graph'lı, INT8 kazancının korunan payı |
|---|---:|---:|---:|---:|---:|
| FP16 | 0,5142 | – | 6,301 | 5,207 | – |
| INT8 D2 final | 0,5041 | 1,01 | 4,928 | 3,796 | – |
| fp8-fp16 | 0,5131 | 0,11 | 5,319 | 4,395 | %57,6 |
| diag-pan-decoder | 0,5124 | 0,19 | 5,503 | 4,335 | %61,8 |

Cevap: diag varyantı INT8 D2 final'ın kazancının model-only'de %58'ini, graph'lıda %62'sini koruyor. fp8-fp16'dan graph'lıda %1,4 hızlı (build aralıkları çakışmıyor), graph'sızda %3,5 yavaş. İkisi de INT8 D2 final'ın gerisinde.

## Adım 2: şu ana kadar

**Yöntem (Taylan'ın 20 Aralık yönüne göre).**
- Batch N modelleri yeniden quantize edilmedi. Batch-1'in Q/DQ'lu ONNX'inin girdi batch boyutu N yapıldı. Tek ek değişiklik: `GatherElements` broadcast etmediği için decoder'ın `anchors` sabiti N kez tekrarlandı. Başka node'a dokunulmadı (node sayısı batch 1'le aynı).
- Aynı yol FP16 (AutoCast), INT8 D2 final ve fp8-fp16 için kullanıldı. D2'nin 640 batch engine'leri kullanılmadı, hepsi yeniden build edildi, böylece aynı turda ölçülecekler.
- Hız ölçümünde 64 ayrı girdi yerine batch başına 8 ayrı görüntü (`latency.py --images 8`, CUDA Graph ölçümünde aynı 8). Bütün üyeler, batch'ler ve boyutlar için aynı. **Bu D2'nin batch ölçümünden bir sapma** (D2 64 kullandı), raporda yöntem notu olarak yazılacak.

**Kontrol (batch 1 ile aynı mı).** Her model için Q ve DQ node sayısı, bütün activation ve weight scale'leri ve DQ okuyan node'lar batch 1'le karşılaştırıldı: 12 modelde de aynı. Ayrıca ONNX Runtime'da batch N çıktısı, her görüntünün batch 1 çıktısıyla D2'nin tespit kuralıyla karşılaştırıldı (skor ≥ 0,5 tespit, aynı sınıf, IoU ≥ 0,9, skor farkı ≤ 0,05). Geçme ölçütü: bulunan ≥ %90, yeni ≤ %10.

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

Q/DQ node sayıları: FP16'da 0, fp8-fp16'da 248, INT8 D2 final'da 263 (batch 1 modelleriyle aynı).

**Build'ler.** 36 build (3 yapılandırma × 2 boyut × 2 batch × 3), kilitli saatte, `results/EK.jsonl`'de `-bs4`/`-bs8` etiketli. 34'ü bitti, hepsi `valid`, başarısız ya da belleğe sığmayan yok (1920 batch 8 dahil). Disk 99 GB boş, 20 GB eşiğinin üstünde.

## Sapmalar ve dürüstlük notları

1. **Girdi sayısı 8** (yukarıda), Taylan'ın yönüyle.
2. **İlk doğrulama yanlış ölçütle yapıldı.** Sorguları sıra sıra karşılaştırınca logit farkı 5,7 çıktı. Sebep, düşük skorlu sorguların sıralanması (top-k eşitlikleri). Eşleştirmeli ve sonra D2'nin tespit kuralıyla değiştirdim. Sonra ORT'yi graph optimizasyonu açıkken koşmuştum (INT8 1920 sıfır tespit verdi); `d2_diag.py`'daki gibi kapalıya çektim ve 12 doğrulamayı yeniden koştum. Önceki doğrulama sonuçları `EK_batch_*.json` içinde üzerine yazıldı.
3. **Log dosyası silindi.** Yeniden koşmadan önce ilk (hatalı) doğrulamanın dört logunu sildim, sonra kalanları `results/logs/ek2_first_attempts/`'e taşıdım. CLAUDE.md "sonuç silinmez" der; bunlar doğrulama logları, ölçüm sonucu değil, ama kuralın tersi, bir hata.
4. **ORT doğrulaması graph optimizasyonu kapalı**, TensorRT'de değil. TensorRT'de batch N engine'inin batch 1 engine'iyle uyumu (D2'nin `check`'i, batch 1'in kendi 2. build'iyle gürültü tabanı) hız turundan sonra koşulacak.

## Sıradaki

1. 2 build'in bitmesi (≈16:20).
2. Adım 2 hız turları: 640 ve 1920 × batch 4 ve 8 (4 tur), her turda 3 üye × 3 build, `latency.py --batch N` ve graph ölçümü dönüşümlü. Tahmini 3–4 saat.
3. TensorRT batch kontrolü.
4. Adım 3a (scale karşılaştırması, takaslar ORT'de, 1–2 sonuç TensorRT'de), sonra 3b (1920 ilk görüntü).
5. Rapor `reports/ek_olcumler_2026-12-22.md`, Salı 12:00'den önce.

## Branch ve commit durumu

`feature/ek-olcumler`, bu ara rapora kadar 15 commit, hepsi hafta sonu. Henüz merge'e hazır değil. `git branch --no-merged master` çıktısı final raporda.
