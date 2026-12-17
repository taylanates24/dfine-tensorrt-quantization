# NV: INT8 attention hatasının temiz tekrarı ve sınırları, 17 Aralık 2026

## 1. Özet

D2'de bulunan INT8 attention hatası, D-FINE ağırlıkları olmadan, rastgele ağırlıklarla üretilen 23 node'luk bir modelde temiz biçimde yeniden üretildi, sınırları çizildi ve TensorRT 10'da da denendi.

- **Hata TensorRT 11.5.0.63'te her denemede çıkıyor:** 3 build'in 3'ünde ve 3 ayrı Python sürecinin 3'ünde hatalı `_gemm_mha_v2` kernel'i seçiliyor (hata 1,409).
- **TensorRT 10.16.1.11'de aynı ONNX doğru sonuç veriyor:** yine fused `_gemm_mha_v2`, hata 0,027. Yani bu bir regresyon.
- **Hata INT8'e özgü değil, D2'deki açıklama da eksikti:**
  - Value projeksiyonu FP16 iken de hata çıkıyor; belirleyici olan, V'nin ağ içinde Transpose'tan geçmesi.
  - TensorRT 11.5'te Q/DQ'suz, 5 node'luk düz FP16 attention da yanlış.
  - Bu tablo, açık duran NVIDIA/TensorRT [#4826](https://github.com/NVIDIA/TensorRT/issues/4826) ("Transpose fused MHA operandına katlanıyor, permütasyon shape'e uygulanıyor, stride'lara uygulanmıyor") ile uyumlu.
- **Taslak:** bu yüzden taslak yeni bir issue değil, #4826'ya eklenecek bir yorum olarak yazıldı: `results/NV_mha_issue/issue_draft.md`. Hiçbir yere bir şey gönderilmedi.

## 2. Sonuç tablosu

`python3 scripts/nv_report.py main`. Kaynaklar `results/NV_mha_runs.jsonl` (etiketler `trt11-v2` ve `trt10`) ve `results/NV_mha_issue/nv_mha_repro.py`. Ayrıntılar:

- **Model:** varsayılan durum INT8 Q/DQ'lu self-attention. 400 token, 8 head, head boyutu 32, batch 1. V, projeksiyon (MatMul + Add) → Reshape → Transpose'tan geliyor; K, [BH, D, N] biçiminde network girdisi. Builder optimization level 3, seed 0. Her satır yalnızca belirttiği şeyi değiştiriyor.
- **Hata:** göreli L2 `||TensorRT − referans|| / ||referans||`, 3 build'in en küçüğü ile en büyüğü. Referanslar, aynı Q/DQ grafiğinin NumPy'da float64 değerlendirmesi ve ONNX Runtime (CPU, graph optimizasyonu kapalı). ONNX Runtime ile NumPy farkı Q/DQ'lu modellerde 0,0003–0,0136, Q/DQ'suz modellerde 0,0002–0,0011.
- **"Hatalı":** NumPy'a göre hata > 0,2. Doğru sonuçlar 0,003–0,031 aralığında, hatalılar 1,36–1,42.
- **Son sütun:** hatalı çıktının en çok uyduğu tek yanlış okuma. Script her durumda, V ya da K'nin bir eksen sırasıyla saklanıp başka bir sırayla okunduğu bütün olasılıkları dener. Örneğin "v yazılış (0,1,2) okunuş (1,0,2)", V'nin [BH, N, D] sırasıyla yazılıp [N, BH, D] sırasıyla okunması demek. Parantez içindeki değer bu yanlış hesapla aradaki fark.

| Koşul | TensorRT | Füzyon kernel'i | Hata (NumPy'a göre, göreli L2) | Hata (ONNX Runtime'a göre) | 3 build'de hatalı | Çıktının uyduğu yanlış okuma |
|---|---|---|---:|---:|---:|---|
| base | 11.5.0.63 | `_gemm_mha_v2_0x6d9ebe454e4511a2af1d0f8cfcbeaeba` | 1,4090 | 1,4091 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0265) |
| base | 10.16.1.11 | `_gemm_mha_v2_0x7dc300a33bdd794903ea541fd5e57cfb` | 0,0270 | 0,0270 | 0/3 |  |
| seed 1 | 11.5.0.63 | `_gemm_mha_v2_0xac35ed0e879b114eb982a880391e998f` | 1,4060 | 1,4061 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0234) |
| seed 1 | 10.16.1.11 | `_gemm_mha_v2_0x35a96f220ad34264a621635909ad6e9d` | 0,0235 | 0,0235 | 0/3 |  |
| seed 2 | 11.5.0.63 | `_gemm_mha_v2_0x34296eef16039d62a807b66bbfd21389` | 1,4106 | 1,4107 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0255) |
| seed 2 | 10.16.1.11 | `_gemm_mha_v2_0x1c298f406c2582472e3114027cbc71a9` | 0,0254 | 0,0254 | 0/3 |  |
| tokens 100 | 11.5.0.63 | `_gemm_mha_v2_0x05017e6316729779dd0deae73c48a949` | 1,3952 | 1,3949 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0251) |
| tokens 100 | 10.16.1.11 | `_gemm_mha_v2_0x97de110f757268661b63affa9576769c` | 0,0257 | 0,0259 | 0/3 |  |
| tokens 2040 | 11.5.0.63 | fusion yok | 0,0267 | 0,0267 | 0/3 |  |
| tokens 2040 | 10.16.1.11 | fusion yok | 0,0267 | 0,0267 | 0/3 |  |
| heads 4 | 11.5.0.63 | `_gemm_mha_v2_0x3fadbb93c534b6fb83e7ae86ebb37d03` | 1,4048 | 1,4048 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0262) |
| heads 4 | 10.16.1.11 | `_gemm_mha_v2_0x2554ad48441278d6fe47231047577ded` | 0,0263 | 0,0264 | 0/3 |  |
| heads 16 | 11.5.0.63 | `_gemm_mha_v2_0x11f9f6abfd76be5cf3adf60cf9ae332a` | 1,4100 | 1,4099 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0228) |
| heads 16 | 10.16.1.11 | `_gemm_mha_v2_0x339843599323a12953dc8d85b4b60023` | 0,0226 | 0,0227 | 0/3 |  |
| head dim 16 | 11.5.0.63 | `_gemm_mha_v2_0xe548a058eee825605208970c0f84beb5` | 1,4111 | 1,4111 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0229) |
| head dim 16 | 10.16.1.11 | `_gemm_mha_v2_0x8735e577bbbf574b212a3f39ef90881f` | 0,0231 | 0,0232 | 0/3 |  |
| head dim 64 | 11.5.0.63 | `_gemm_mha_v2_0xd2754720471526010f266ecd0a1533a1` | 1,4118 | 1,4118 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0238) |
| head dim 64 | 10.16.1.11 | `_gemm_mha_v2_0x35399447fce6522ffc6c0922eabe356b` | 0,0239 | 0,0239 | 0/3 |  |
| batch 4 | 11.5.0.63 | `_gemm_mha_v2_0xcf943ce4753c0bccfc25fa38e890de0c` | 1,4145 | 1,4145 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0271) |
| batch 4 | 10.16.1.11 | `_gemm_mha_v2_0xa2104af0616e6c4d92f5c82225435eaa` | 0,0269 | 0,0270 | 0/3 |  |
| level 5 | 11.5.0.63 | `_gemm_mha_v2_0x6d9ebe454e4511a2af1d0f8cfcbeaeba` | 1,4090 | 1,4091 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0265) |
| level 5 | 10.16.1.11 | `_gemm_mha_v2_0x7dc300a33bdd794903ea541fd5e57cfb` | 0,0270 | 0,0270 | 0/3 |  |
| level 5, tokens 2040 | 11.5.0.63 | fusion yok | 0,0267–0,0269 | 0,0267–0,0269 | 0/3 |  |
| level 5, tokens 2040 | 10.16.1.11 | fusion yok | 0,0267 | 0,0267 | 0/3 |  |
| Q/DQ attn (value projection FP16) | 11.5.0.63 | `_gemm_mha_v2_0x6d9ebe454e4511a2af1d0f8cfcbeaeba` | 1,4095 | 1,4096 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0246) |
| Q/DQ attn (value projection FP16) | 10.16.1.11 | `_gemm_mha_v2_0x7dc300a33bdd794903ea541fd5e57cfb` | 0,0252 | 0,0253 | 0/3 |  |
| Q/DQ vproj (attention FP16) | 11.5.0.63 | `_gemm_mha_v1_0x83073047cf32aa768c56a7a4555e159a` | 1,4144 | 1,4144 | 3/3 | tek okumayla açıklanmıyor (en yakın 1,3498) |
| Q/DQ vproj (attention FP16) | 10.16.1.11 | fusion yok | 0,0056 | 0,0056 | 0/3 |  |
| Q/DQ qk only | 11.5.0.63 | fusion yok | 0,0229 | 0,0229 | 0/3 |  |
| Q/DQ qk only | 10.16.1.11 | fusion yok | 0,0229 | 0,0229 | 0/3 |  |
| Q/DQ noattn (attention MatMul inputs FP16) | 11.5.0.63 | `_gemm_mha_v1_0x83073047cf32aa768c56a7a4555e159a` | 1,4146 | 1,4146 | 3/3 | tek okumayla açıklanmıyor (en yakın 1,3501) |
| Q/DQ noattn (attention MatMul inputs FP16) | 10.16.1.11 | fusion yok | 0,0124 | 0,0124 | 0/3 |  |
| no Q/DQ (FP16) | 11.5.0.63 | `_gemm_mha_v1_0x83073047cf32aa768c56a7a4555e159a` | 1,4149 | 1,4149 | 3/3 | tek okumayla açıklanmıyor (en yakın 1,3504) |
| no Q/DQ (FP16) | 10.16.1.11 | fusion yok | 0,0035–0,0036 | 0,0035–0,0036 | 0/3 |  |
| V network input | 11.5.0.63 | `_gemm_mha_v2_0x884d592f09f87dcd8da0503c28aafbcc` | 0,0247 | 0,0248 | 0/3 |  |
| V network input | 10.16.1.11 | `_gemm_mha_v2_0x884d592f09f87dcd8da0503c28aafbcc` | 0,0247 | 0,0248 | 0/3 |  |
| V network input, no Q/DQ (FP16) | 11.5.0.63 | `_gemm_mha_v1_0xfc0a58dc5e6cf11006af42d8da281ce8` | 1,4169 | 1,4169 | 3/3 | k yazılış (0, 1, 2) okunuş (0, 2, 1) (0,0034) |
| V network input, no Q/DQ (FP16) | 10.16.1.11 | fusion yok | 0,0035 | 0,0035 | 0/3 |  |
| K Transpose of network input | 11.5.0.63 | `_gemm_mha_v2_0x6d9ebe454e4511a2af1d0f8cfcbeaeba` | 1,4090 | 1,4091 | 3/3 | v yazılış (0, 1, 2) okunuş (1, 0, 2) (0,0265) |
| K Transpose of network input | 10.16.1.11 | `_gemm_mha_v2_0x7dc300a33bdd794903ea541fd5e57cfb` | 0,0270 | 0,0270 | 0/3 |  |
| K Transpose of network input, no Q/DQ (FP16) | 11.5.0.63 | `_gemm_mha_v2_0x3ddada7b43d6789d76152d889594e35b` | 1,4114 | 1,4114 | 3/3 | v yazılış (1, 0, 2) okunuş (0, 1, 2) (0,0038) |
| K Transpose of network input, no Q/DQ (FP16) | 10.16.1.11 | `_gemm_mha_v2_0x3ddada7b43d6789d76152d889594e35b` | 1,4114 | 1,4114 | 3/3 | v yazılış (1, 0, 2) okunuş (0, 1, 2) (0,0038) |
| K projection | 11.5.0.63 | `_gemm_mha_v2_0x31c77fa0544d9a15433de806a38acf11` | 1,3714 | 1,3714 | 3/3 | tek okumayla açıklanmıyor (en yakın 1,4047) |
| K projection | 10.16.1.11 | `_gemm_mha_v2_0x6be3150df2858f9b83e6d7dcfa572c40` | 0,0312 | 0,0315 | 0/3 |  |
| K projection, no Q/DQ (FP16) | 11.5.0.63 | `_gemm_mha_v2_0xe52fa21ac71c7995f6e746cdd9ad7077` | 1,3574 | 1,3574 | 3/3 | tek okumayla açıklanmıyor (en yakın 1,4051) |
| K projection, no Q/DQ (FP16) | 10.16.1.11 | `_gemm_mha_v2_0xe52fa21ac71c7995f6e746cdd9ad7077` | 1,3574 | 1,3574 | 3/3 | tek okumayla açıklanmıyor (en yakın 1,4051) |
| V and K network inputs, no Q/DQ (FP16), tokens 2040 | 11.5.0.63 | fusion yok | 0,0041 | 0,0041 | 0/3 |  |
| V and K network inputs, no Q/DQ (FP16), tokens 2040 | 10.16.1.11 | fusion yok | 0,0041 | 0,0041 | 0/3 |  |
| no Q/DQ (FP16), tokens 2040 | 11.5.0.63 | fusion yok | 0,0042 | 0,0042 | 0/3 |  |
| no Q/DQ (FP16), tokens 2040 | 10.16.1.11 | fusion yok | 0,0042 | 0,0042 | 0/3 |  |

Yeni süreç kontrolü (`python3 scripts/nv_report.py separate`, `results/NV_mha_separate_process.jsonl`): varsayılan durum her sürümde 3 ayrı Python sürecinde birer build.

| TensorRT | Süreç | Füzyon kernel'i | Hata (NumPy'a göre) | Hatalı |
|---|---:|---|---:|---|
| 11.5.0.63 | 1 | `_gemm_mha_v2_0x6d9ebe454e4511a2af1d0f8cfcbeaeba` | 1,4090 | evet |
| 11.5.0.63 | 2 | `_gemm_mha_v2_0x6d9ebe454e4511a2af1d0f8cfcbeaeba` | 1,4090 | evet |
| 11.5.0.63 | 3 | `_gemm_mha_v2_0x6d9ebe454e4511a2af1d0f8cfcbeaeba` | 1,4090 | evet |
| 10.16.1.11 | 1 | `_gemm_mha_v2_0x7dc300a33bdd794903ea541fd5e57cfb` | 0,0270 | hayır |
| 10.16.1.11 | 2 | `_gemm_mha_v2_0x7dc300a33bdd794903ea541fd5e57cfb` | 0,0270 | hayır |
| 10.16.1.11 | 3 | `_gemm_mha_v2_0x7dc300a33bdd794903ea541fd5e57cfb` | 0,0270 | hayır |

**Bağımsız kontrol:** Polygraphy 0.53.6 (`polygraphy run <model> --trt --onnxrt`, kendi rastgele girdileriyle) TensorRT 11.5'te iki modelde de FAILED veriyor: 23 node'luk INT8 ve 5 node'luk FP16. Çıktı `results/NV_polygraphy_check.txt`'de.

**Ne söylüyor?**

1. **Hata rastgele ağırlıklarla çıkıyor,** üç farklı seed'de. Ağırlıkların özel bir özelliği gerekmiyor, D-FINE ağırlığına hiç gerek kalmadı.
2. **TensorRT 11.5'te INT8'de belirleyici olan V'nin kaynağı.**
   - V, Reshape+Transpose'tan geliyorsa yanlış. Value projeksiyonunun INT8 ya da FP16 olması fark etmiyor.
   - V doğrudan [BH, N, D] girdisiyse doğru.
   - Yanlış çıktı, V'nin [BH, N, D] olarak yazılıp Transpose öncesindeki [N, BH, D] sırasıyla okunmasına uyuyor (0,023–0,027).
   - Bu, D2'deki ölçümün aynısı. D2'deki "value projeksiyonu INT8 olmalı" çıkarımı ise eksikti.
3. **Token, head sayısı, head boyutu, batch ve builder level 3 ya da 5'in hiçbiri hatayı değiştirmiyor.** Tek istisna 2040 token: fusion olmuyor, sonuç doğru. Bu, dokümandaki INT8 MHA sınırıyla (S ≤ 512) ve D2b'de 1920'de hatanın görülmemesiyle tutarlı.
4. **Q/DQ yerleşimi:**
   - Hepsi INT8 ve "attn" (projeksiyon FP16): yanlış (`_gemm_mha_v2`).
   - Yalnızca Q ve K INT8: fusion yok, doğru.
   - Yalnızca value projeksiyonu INT8 ("vproj") ve D2'nin geçici çözümü ("noattn"): bu küçük modelde attention FP16 `_gemm_mha_v1` ile fused oluyor ve o da yanlış. Tam D-FINE modelinde ise geçici çözüm doğru sonuç vermişti (D2). Orada FP16 attention farklı bir kalıpla, Q ve K'nin aynı tampondan geldiği bir `_gemm_mha_v2`'yle çalışıyor.
5. **TensorRT 10.16.1:**
   - Bütün INT8 durumları doğru.
   - FP16'da iki kalıp 10.16'da da aynı kernel adıyla yanlış: K bir network girdisinin Transpose'u, ve K projeksiyon+Reshape+Transpose.
   - Diğer FP16 durumlarında 10.16 fusion yapmıyor ve doğru sonuç veriyor.
   - Yani INT8 hatası ve 5 node'luk FP16 hatası 11.x'te çıkmış; K-transpose FP16 hatası 10.16'da zaten var.

## 3. Ne yapıldı (ayrıntılı)

1. **Kopya:** `results/D2_mha_repro/` içeriği `results/NV_mha_issue/from_D2_mha_repro/` altına kopyalandı; asıl klasöre dokunulmadı. Bu kopya D-FINE ağırlıklarını içerdiği için issue'ya eklenmeyecek.
   - Not: D2 repro'su 22 değil 23 node'lu. Sayım ONNX dosyasından yapıldı.
2. **Bağımsız script:** `results/NV_mha_issue/nv_mha_repro.py`. Yalnızca tensorrt, onnx, onnxruntime, numpy ve cuda-python kullanıyor; torch ve repo kodu yok. Yaptıkları:
   - Aynı yapıyı (sequence-first `torch.nn.MultiheadAttention` düzeni) NumPy'da sabit seed'le rastgele ağırlık ve girdilerle üretiyor ve ONNX'i elle yazıyor (opset 19, FP16 tensörler).
   - Q/DQ scale'leri her tensörün max(|x|)/127'si, W_v için çıkış kanalı başına.
   - Parametreler: token, head, head boyutu, batch, Q/DQ yerleşimi (`all`, `attn`, `vproj`, `qk`, `noattn`, `none`), V kaynağı (`proj`, `input`), K kaynağı (`input`, `input_t`, `proj`), builder level, seed.
   - Her build'de yeni bir builder ve boş bir timing cache kullanıyor.
   - Çıktıyı ONNX Runtime ve NumPy ile karşılaştırıyor, `mha` içeren layer'ların kernel adlarını ve en yakın yanlış okumayı basıyor.
   - Bağımlılıklar `results/NV_mha_issue/requirements.txt`'de.
3. **Matris:** `scripts/nv_matrix.py` her koşulu ayrı bir Python sürecinde (`python -I`) 3 build'le koşturdu. Satırlar `results/NV_mha_runs.jsonl`'a gitti. Varsayılan durum ayrıca her sürümde 3 ayrı süreçte birer build olarak koşturuldu.
4. **TensorRT 10:** `./.condaenv-trt10`, conda-forge, Python 3.11.9. pip ile `tensorrt-cu12==10.16.1.11` (en yeni 10.x), onnx 1.21.0, onnxruntime 1.30.0, numpy 2.4.6, cuda-python 12.9.11 kuruldu. Kurulum ilk denemede oldu; tam liste `results/NV_trt10_requirements.lock`'ta. Ana ortama ve `.condaenv-yolo`'ya dokunulmadı.
5. **Önceki kayıtlar ve doküman:** bir web-fetch ajanıyla okundu (4. bölümde).
6. **Issue taslağı ve ekler:** `results/NV_mha_issue/` altında.
7. **Kilit:** bütün GPU işleri, ortam kurulumu da dahil, `gpu_run.sh` ile kilit altında koştu. Toplam GPU kullanımı bir saatin altında kaldı (17:11–17:44 arası, beklemeler dahil).

## 4. Önceki kayıtlar ve doküman

**GitHub issue'ları** (NVIDIA/TensorRT; hepsi açık, hiçbirinde NVIDIA yanıtı yok):

- [#4826](https://github.com/NVIDIA/TensorRT/issues/4826): "TRT 11.2: Transpose of a network input folded into a fused MHA operand with the permutation applied to the shape but not to the strides". TensorRT 11.2.1.2, RTX PRO 6000 Blackwell, FP16/BF16, Q/DQ yok, `_gemm_mha_v2` ve `_gemv_mha_v1`.
  - Bir yorumcu hatayı 11.3.0.99'da, Jetson Thor ve Orin'de de görüyor.
  - Aynı yorumcu, transpose edilen tensörün attention giriş projeksiyonunun çıktısı da olabildiğini yazıyor. Bu bizim V durumumuzun tam karşılığı.
  - Rapor sahibinin geçici çözümü: transpose edilen tensörü ek çıkış yapmak. D2'de "value exposed" ile bulduğumuzun aynısı.
- [#5001](https://github.com/NVIDIA/TensorRT/issues/5001): TensorRT 11.5.0.63, RTX 3050 Laptop (sm_86), FP16. K Reshape+Transpose'tan geliyor, `_gemm_mha_v2` yanlış sonuç veriyor. Q/DQ yok.
- [#3777](https://github.com/NVIDIA/TensorRT/issues/3777): TensorRT 10.0 sürüm notundaki `_gemm_mha_v2` doğruluk uyarısı. Kapalı, 10.0 GA'da düzeltildi. Bizimle doğrudan ilgili değil.

**Sürüm notları:** 11.0.0–11.5.0 ile 10.13.3, 10.14.1, 10.15.1, 10.16.0 ve 10.16.1 açıldı (10.13.0 ve 10.13.2 açılmadı). Transpose'un attention'a katlanmasına, `_gemm_mha_v1/v2`'ye ya da fused MHA'nın yanlış sonuç vermesine dair bir kayıt bulunmadı. En yakınları:

- 11.5.0 Known Issue: FP8 attention çıkışı quantize edilince anahtar uzunluğu değişirse yanlış sonuç.
- 10.14.1 Limitation: özel maske ve dinamik uzunlukla INT8/FP8 `IAttention` fused desteklenmiyor.

İkisi de bizim durumumuz değil.

**Doküman:** "Fused Attention", TensorRT 11.5.0 ([link](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/transformers-fused-attention.html)), ve şekil `mha-fusion-pattern-fp8-int8-ver3.svg` ([link](https://docs.nvidia.com/deeplearning/tensorrt/latest/_images/mha-fusion-pattern-fp8-int8-ver3.svg)).

- **Dokümanda yazan:**
  - INT8 kalıbında Q/DQ query'de, key^T'de, softmax çıktısında, value'da ve isteğe bağlı olarak BMM2 çıktısında.
  - INT8 sınırları: head boyutu 16/32/64, S ≤ 512, SM75–SM90, SM120, SM121.
  - Şekilde Transpose ya da Reshape yok.
- **Karşılaştırma:** bizim "all" yerleşimimiz BMM girişlerinde bu kalıba birebir uyuyor. Çıkış Q/DQ'su BMM2'nin hemen ardında değil, Transpose+Reshape'ten sonra; bu kısım isteğe bağlı. 400 token, head boyutu 32 ve SM89 sınırlar içinde.
- **Çıkarım:** yerleşim desteklenen kalıba uyuyor. Bu yüzden hata "desteklenmeyen kalıp sessizce yanlış sonuç veriyor" diye değil, "desteklenen kalıpta, operand Transpose'tan geldiğinde sessizce yanlış sonuç" diye bildirilmeli. TensorRT hiçbir uyarı vermiyor.

## 5. Beklenmeyen durumlar

1. **FP16 attention da yanlış.** 5 node'luk Q/DQ'suz modelde TensorRT 11.5 fused `_gemm_mha_v1` seçiyor ve yanlış sonuç veriyor; K'yi [BH, N, D] sırasıyla okuyor (0,0034). Bu, D2'nin FP16 ve INT8 tam modellerinde görülmedi: o engine'lerde attention, Q ve K'nin aynı tampondan geldiği başka bir `_gemm_mha_v2` kalıbıyla fused ve doğru.
   - **Doğrulama:** iki ayrı harness (script ve Polygraphy) aynı sonucu veriyor.
   - **Sonuç:** D-FINE'ın FP16 sonuçlarını etkilemiyor (D1 mAP'i doğruydu). Ama başka modellerde FP16 sonuçlarının da etkilenebileceği anlamına geliyor.
2. **D2'nin açıklaması eksikti.** "Value projeksiyonu INT8 iken" koşulu gerekli değil. V'nin ağ içindeki Transpose'tan gelmesi yetiyor. D2'nin geçici çözümü (attention MatMul'larını INT8 dışında bırakmak) tam modelde doğru sonuç veriyor, ama bu küçük modelde FP16 yolu da yanlış olduğu için genel bir çözüm değil.
3. **Kernel adlarındaki sayı durumdan duruma değişiyor.** Seed, şekil ve sürüm değişince yeni bir ad çıkıyor. Bazı FP16 kernel'leri 10.16 ve 11.5'te aynı adı taşıyor (`0x3ddada7b…`, `0xe52fa21a…`).
4. **Script'in ilk sürümü:** matris önce `trt11` etiketiyle, K/V kaynağı seçeneği ve yanlış okuma araması olmayan ilk sürümle koşturuldu (16 koşul). Ortak koşullarda sonuçlar ikinci sürümle aynı: base 1,409, 3/3 hatalı. Satırlar silinmedi; tablo `trt11-v2` ve `trt10` etiketlerinden.

## 6. Çözülemeyen hatalar

Yok. TensorRT 10 kurulumu ilk denemede oldu.

## 7. Taylan'ın kararını bekleyen sorular

1. **Yorum mu, yeni issue mu?** Taslak #4826'ya yorum olarak yazıldı.
   - Gerekçe: ölçümler o issue'daki açıklamayla ("permütasyon shape'e uygulanıyor, stride'lara uygulanmıyor") uyumlu, issue açık ve TensorRT 11.x'i kapsıyor.
   - Alternatif: INT8 ve 10.16 → 11.5 regresyonu vurgusuyla ayrı bir issue. Başlık önerisi taslağın başında.
   - Önerim yorum. Kök neden aynı görünüyor; ayrı issue, ilgiyi bölebilir.
2. **Ekler:** taslak 5 node'luk FP16 durumunu da içeriyor, çünkü en küçük tekrar o. Yalnızca INT8 durumunun bildirilmesi isteniyorsa o kısmı çıkarırım.
3. **Ortam bilgisi:** taslakta WSL2, Windows 11 ve sürücü 621.47 açıkça yazıyor. Paylaşmak istemediğin bir ayrıntı varsa söyle.

## 8. Branch ve commit durumu

- **Durum:** commit yok, branch değiştirilmedi. Yalnızca NV/nv önekli yeni dosyalar yazıldı; mevcut dosyalara dokunulmadı ve hiçbiri taşınmadı.
- **`.condaenv-trt10`:** şu an `.gitignore`'da değil (`git check-ignore` boş döndü). Oturum 1 ekleyecek, o zamana kadar commit'lere girmemeli. Boyutu 6,6 GiB.

Önerilen commit'ler:

1. `NV: add standalone reproducer of the fused attention layout bug` → `results/NV_mha_issue/nv_mha_repro.py`, `results/NV_mha_issue/requirements.txt`, `results/NV_mha_issue/*.onnx` (2), `results/NV_mha_issue/output_*.txt` (3), `results/NV_mha_issue/from_D2_mha_repro/` (5 dosya, D2'nin kopyası)
2. `NV: add condition matrix, TensorRT 10 runs and Polygraphy check` → `scripts/nv_matrix.py`, `results/NV_mha_runs.jsonl`, `results/NV_mha_separate_process.jsonl`, `results/NV_polygraphy_check.txt`, `results/NV_trt10_requirements.lock`
3. `NV: add issue draft, table script and report` → `results/NV_mha_issue/issue_draft.md`, `scripts/nv_report.py`, `reports/NV_mha_repro_2026-12-17.md`

## 9. Sonraki faz için öneri

- **D2-yan:** `./.condaenv-trt10` hazır. Ayrıca TensorRT 10.16.1'de bu attention hatası INT8'de görülmediği için tam D-FINE INT8 modelinin (attention dahil) 10.16'da doğru çalışıp çalışmadığı da bakılmaya değer.
- **Issue:** Taylan açtıktan ya da yorum yazdıktan sonra NVIDIA bir sürümde düzeltirse, bu script ile tekrar denenebilir.
