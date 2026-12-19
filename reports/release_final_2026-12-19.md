# Yayın öncesi son faz, 19 Aralık 2026

## 1. Özet

`feature/f1920c-int8` ve `feature/d2c-first-image` master'a `--no-ff` ile merge edildi, conflict çıkmadı. Tablolar, grafikler ve LinkedIn kaynak dosyası yeniden üretildi; F1920c satırları `docs/RESULTS.md`'ye ve `docs/linkedin/sources.*`'a girdi, `release_tables.py --check` ve `linkedin_sources.py --check` temiz. README ve `docs/RESULTS.md`'ye istenen iki cümle eklendi. Bu iş `feature/release-final` branch'inde, master'a merge edildi (bölüm 6). GPU kullanılmadı, yeni ölçüm yok.

## 2. Merge commit'leri

| Branch | Merge commit |
|---|---|
| `feature/f1920c-int8` | `16192a9` |
| `feature/d2c-first-image` | `3562e11` |

Merge'ler ana ağaçta master'da yapıldı. Başlarken ana ağacın klasöründe üç `claude` oturumu açıktı ama hiçbiri çalışmıyordu (dosya değişikliği yok, CPU kullanımı ihmal edilebilir), GPU kilidi boştu. İlk merge'i yanlışlıkla `feature/release-final` üzerinde yapmıştım; o branch'i, yalnızca benim açtığım ve henüz hiçbir yere gitmemiş bir branch olarak silip merge'i master'da yeniden yaptım.

## 3. README ve docs/RESULTS.md'ye giren metinler

İki cümle de `scripts/release_tables.py` tarafından `results/`'tan üretiliyor (README'de `NOTES` işaretleri arasında, `docs/RESULTS.md`'de bölüm 6'nın sonunda ve yeni bölüm 7'de). Elle rakam yazılmadı.

- On the 1920x1088-adapted D-FINE-M, INT8 (D2 final) reaches mAP50-95 0.5041 against 0.5142 for FP16, a loss of 1.01 points. A diagnostic variant that leaves the first half of the encoder in FP16 reaches 0.5124, a loss of 0.19 points; its speed was not measured.
- The INT8 loss of D-FINE-M at 640x640 is 0.24 points for the calibration list used here, but changing only the first image of that list moved it between 0.19 and 0.99 points; the main number did not change.

Kaynak satırlar: 1920 için `F1920c_dfine-m_fp16_...`, `F1920c_dfine-m_int8_...` ve `F1920c_diag_dfine-m_int8_tf32-on-f1920-1920x1088-diag-pan-decoder-b1_trt-eval_20261219-023010` (hızı ölçülmedi); 640 için D1 FP16, D2 final ve `D2c_...-first-high`/`-first-typical` TensorRT eval satırları.

## 4. Yeniden üretilen dosyalar

- `docs/RESULTS.md` (bölüm 6'ya F1920c TensorRT satırları ve engine latency tablosu, bölüm 6'ya tanı cümlesi, yeni bölüm 7), `README.md` (NOTES bloğu)
- `docs/linkedin/sources.json`, `docs/linkedin/sources.md` (7_f1920 beş satır da dolu; "Source" sütununda F1920c artık `reports/F1920c_2026-12-19.md`'ye işaret ediyor)
- `docs/figures/*`: `release_figures.py` koştu, hiçbir dosya değişmedi (F1920c grafiklere girmiyor).
- Script değişiklikleri: `scripts/release_data.py` (`f1920_diag`, `d2c`), `scripts/release_tables.py` (`notes`, NOTES işaretleri), `scripts/linkedin_sources.py` (F1920c rapor yolu).

## 5. Kontroller

| Kontrol | Sonuç |
|---|---|
| `release_tables.py --check` | up to date, çıkış kodu 0 |
| `linkedin_sources.py --check` | up to date, çıkış kodu 0 |
| `r1_audit.py` (commit'lerden sonra, 167 commit, 4035 blob) | secrets 0, local (yerel kelime listesi) 0; büyük dosya 9, binary 20, yazar 2, personal 5 |

`r1_audit.py` "sıfır bulgu" vermiyor; R1'deki denetimle aynı bulguları veriyor: büyük dosya, binary ve personal sayıları R1'in denetimiyle aynı, ve personal'ın beş dizgisinin de dosya listesi aynı (`data/r1_audit.json` ile `data/r1_audit_final.json` karşılaştırıldı). F1920c ve D2c merge'i yeni bir büyük dosya, binary ya da kişisel dizgi getirmedi. Personal bulguların ne olduğu R1 raporunda ve çıktıda; bu raporda tekrarlanmadı.

## 6. docs/linkedin/sources.md, 7_f1920 bölümü


| id | Value | Unit | What | CUDA Graph | Source |
|---|---|---|---|---|---|
| before | 0.1409214243414985 | mAP50-95 | D-FINE-M at 1920x1088, COCO val2017 enlarged to that size, 640-trained weights, PyTorch FP32 | – | reports/F1920a_2026-12-18.md; `F1920a_dfine-m_fp32_torch-eval_20261218-114446` |
| after | 0.5146533715589878 | mAP50-95 | D-FINE-M at 1920x1088, COCO val2017 enlarged to that size, adapted weights, PyTorch FP32 | – | reports/F1920b_2026-12-19.md; `F1920b_dfine-m_fp32_torch-eval_20261219-003811` |
| trt_fp32 | 0.5145824860252429 | mAP50-95 | D-FINE-M at 1920x1088, COCO val2017 enlarged to that size, adapted weights, TensorRT FP32 | – | reports/F1920c_2026-12-19.md; `F1920c_dfine-m_fp32_tf32-off-1920x1088-f1920-b1_trt-eval_20261219-020439` |
| trt_fp16 | 0.5142403001145597 | mAP50-95 | D-FINE-M at 1920x1088, COCO val2017 enlarged to that size, adapted weights, TensorRT FP16 | – | reports/F1920c_2026-12-19.md; `F1920c_dfine-m_fp16_tf32-on-1920x1088-f1920-autocast-b1_trt-eval_20261219-020655` |
| trt_int8 | 0.5041386225298573 | mAP50-95 | D-FINE-M at 1920x1088, COCO val2017 enlarged to that size, adapted weights, TensorRT INT8 (D2 final) | – | reports/F1920c_2026-12-19.md; `F1920c_dfine-m_int8_tf32-on-f1920-1920x1088-encoder-decoder-noattn-nocoord-entropy-n500-b1_trt-eval_20261219-020906` |

## 7. Protokolden sapmalar

Yok.

## 8. Beklenmeyen durumlar

- Ana ağaçta başka `claude` oturumları açıktı (bölüm 2). "Kimse çalışmıyorken" koşulunu dosya değişikliği ve CPU kullanımına bakarak değerlendirdim; oturumların içinde ne yaptığını göremem. Doğrulama: merge'den önce ve sonra `git status` temizdi, merge'ler conflict'siz geçti.

## 9. Çözülemeyen hatalar

Yok.

## 10. Taylan'ın kararını bekleyen sorular

Yok. D2c'nin diğer iki önerisi (kaybın yeri, 1920'de aynı deneme) yayından sonraya bırakıldı.

## 11. Branch ve commit durumu

- `feature/release-final`: master'dan açıldı, rapor commit'inden sonra master'a `--no-ff` ile merge edilecek (onay vardı). Merge sonrası branch silinir.
- `feature/r1-release`, `feature/r1-release-clean`, `feature/r1-release-final` ve `feature/r1-publish`'e dokunulmadı. Push yapılmadı, origin'e dokunulmadı.
- Bekleyen commit: yok.
- \`git branch --no-merged master\`: yalnızca \`feature/r1-release\`, \`feature/r1-release-clean\`, \`feature/r1-release-final\` (hiçbir zaman merge edilmeyecek) ve bu branch. Diğer feature branch'leri master'a merge edilmiş; worktree'leri duruyor, silinmedi.

## 12. Sonraki adım

Taylan'ın repoyu açması: origin ve push kararı Taylan'da.
