# D2 kademeli INT8: ara durum (adım 1 ve 2)

16 Aralık 2026 akşamı (Europe/Istanbul). Ara durumdur, faz raporu değildir. Tablolar `scripts/d2_kademeli.py table` ile `results/` dosyalarından üretildi. Calibration: entropy, 500 görüntü. Quantize edilmeyen kısım FP16, girdi ve çıktılar FP32.

## Özet

- **Çöküşün yeri bulundu.** TensorRT, self-attention'ın iki MatMul'unu ve Softmax'ını tek bir INT8 kernel'de (`_gemm_mha_v2`) birleştiriyor ve bu kernel yanlış sonuç veriyor. Modelde beş self-attention var: encoder'da 1, decoder'da 4.
- **Çözüm adayı küçük:** her attention'da yalnızca bir ya da iki MatMul'u INT8 dışında bırakmak. Encoder ve decoder parçalarında hatayı gideriyor. Tam mAP ölçümü şu an koşuyor.
- **Kabul ölçütünü henüz hiçbir adım sağlamıyor.** Backbone'u INT8 yapmak engine'i hızlandırmadı, yavaşlattı.

## Adım 1 ve 2

Adım 2'de TensorRT ONNX Runtime'dan 12,13 puan ayrıldığı için kuyruk durdu. Bu yüzden 2. ve 3. build ile latency alınmadı.

| Yapılandırma | INT8 node | mAP50-95 (TensorRT) | FP16'ya fark (puan) | mAP50-95 (ONNX Runtime) | TensorRT − ONNX Runtime (puan) | Model-only (ms) [build aralığı] | End-to-end (ms) [build aralığı] | FP16'ya göre süre | INT8 içeren layer (yalnızca INT8) | Kabul |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 referansı | 0 | 0,5223 | 0 | | | 2,825 [2,790–2,849] | 7,166 [7,135–7,196] | 0 | | |
| backbone-entropy-n500 | 63 | 0,5162 | -0,61 | 0,5158 | 0,04 | 3,121 [3,109–3,154] | 7,272 [7,257–7,450] | %10,5 | %28,6 (%17,7) | hayır: doğruluk ve hız |
| backbone-encoder-entropy-n500 | 139 | 0,3929 | -12,94 | 0,5142 | -12,13 | ölçülmedi | ölçülmedi | ölçülmedi | %56,6 (%43,7) | hayır: doğruluk |

| Yapılandırma | Backbone (ms) | Encoder (ms) | Decoder (ms) |
|---|---:|---:|---:|
| FP16 referansı | 1,224 | 1,250 | 1,375 |
| backbone-entropy-n500 | 1,680 | 1,416 | 1,356 |
| backbone-encoder-entropy-n500 | ölçülmedi | ölçülmedi | ölçülmedi |

İlk tabloda süre, protokoldeki gibi 3 build'in medyanı, köşeli parantezde en küçük ve en büyük build. FP16 referansı D1b'nin aynı akşam WSL2'de, kilitli saatte ölçtüğü 3 engine. İkinci tablo IProfiler ile layer layer ölçüldü, toplamı gerçek latency'den büyüktür. Bloklar arası karşılaştırma içindir.

- **Adım 1, yalnızca backbone:** TensorRT ve ONNX Runtime aynı sonucu veriyor, yani engine doğru. Ama doğruluk sınırın 0,11 puan dışında ve engine FP16'dan %10,5 yavaş.
- **Neden yavaş:** convolution'lar INT8'de hızlanmıyor (toplam 0,93 ms, FP16'da 0,83 ms). Üstüne biçim dönüştüren `Reformat` layer'ları 17'den 45'e, süreleri 0,19 ms'den 0,56 ms'ye çıkıyor.
- **Adım 2, backbone + encoder:** calibration'ın kendi kaybı küçük. ONNX Runtime'da encoder'ı eklemek yalnızca 0,16 puan götürüyor. TensorRT'deki düşüş aşağıdaki hatadan geliyor.

## Çöküşün nedeni

Yöntem: model parçalara bölündü, her parçaya ONNX Runtime'ın girdileri verildi ve iki runtime'ın çıktısı karşılaştırıldı (Polygraphy, 4 sabit val görüntüsü). Hata = fark / ONNX Runtime değeri (L2). Bu bir teşhis ölçümüdür, mAP değildir.

| Parça | Hata |
|---|---:|
| Encoder: self-attention | 0,649 |
| Encoder: feed-forward (GELU dahil) | 0,009 |
| Encoder: FPN/PAN convolution'ları | 0,042–0,056 |
| Decoder 0. katman: self-attention | 1,695 |
| Decoder 0. katman: cross-attention ve gateway | 0,017 |
| Decoder 0. katman: feed-forward | 0,025 |
| Decoder 0. katman: kutu head'leri | 0,011–0,017 |

| Encoder self-attention'ında denenen | Hata |
|---|---:|
| Olduğu gibi | 0,649 |
| FP32 Q/DQ scale | 0,649 |
| `MatMul_4` (softmax × value) INT8 dışında | 0,012 |
| `MatMul_3` ve `MatMul_4` INT8 dışında | 0,007 |

- **Ölçülen:** query, key ve value projeksiyonları doğru, attention çıktısı yanlış. Aynı attention tek başına build edilince farklı bir kernel derleniyor ve sonuç doğru çıkıyor.
- **Çıkarım:** hata, TensorRT'nin belli bir bağlamda ürettiği INT8 attention kernel'inde. TensorRT'nin içini göremediğim için kernel'in neyi yanlış hesapladığını bilmiyorum.
- **FP32 scale işe yaramıyor:** scale'lerin tipi neden değil.
- **Decoder'ın tamamı:** `MatMul_4` hariç tutulunca kutu çıktısının hatası 0,336'dan 0,014'e iniyor.

## Sürüm notları

Kurulu TensorRT 11.5.0 en yeni sürüm. [11.x sürüm notlarında](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/release-notes-11/11.5.0.html) RTX 40 serisi için bu hataya uyan bir kayıt bulunamadı. ModelOpt 0.49.0 da [yayımlanmış](https://nvidia.github.io/Model-Optimizer/reference/0_changelog.html) en yeni sürüm. Önerilen bir sürüm değişikliği yok.

## Şu an koşanlar

Her biri için ONNX Runtime ve TensorRT mAP'i, 3 build, latency ve layer süresi:

1. Backbone + encoder INT8, `MatMul_4` FP16
2. Backbone + encoder INT8, `MatMul_3` ve `MatMul_4` FP16. TensorRT bu durumda attention'ı FP16 olarak birleştirebiliyor, daha hızlı olabilir.
3. Yalnızca encoder INT8, attention FP16. Sırada yoktu. Backbone hem yavaşlattığı hem doğruluk kaybettirdiği için eklendi.

Sonra decoder (adım 3). Tam INT8'in ONNX Runtime'daki sonucu 0,4871, yani decoder'ın büyük kısmı calibration'dan da kaybediyor. Kutu hesabını yapan küçük Add ve Mul node'larını FP16 bırakmak ilk denenecek şey.

## Düzeltmeler

- INT8'e çevrilen node sayısı daha önce tekrarlarla 275 (64/84/127) yazılmıştı. Benzersiz sayı 262: backbone 63, encoder 76, decoder 123.
- Adım 1'in ilk üç layer süresi ölçümünde her blok, FP16 olanlar dahil, yaklaşık iki kat uzun çıktı. Nedeni belirlenemedi. Satırlar `invalid` işaretlendi, engine'ler FP16 ile dönüşümlü yeniden ölçüldü.
- Adım 1'in 2. build'inin 3. tekrarında latency 4,55 ms çıktı, diğer iki tekrar 3,10 ve 3,15 ms. Saat kilitliydi, nedeni belirlenemedi. Build değeri tekrarların medyanı olduğu için sonucu değiştirmiyor.
