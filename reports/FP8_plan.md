# FP8 fazı: plan notu (19 Aralık 2026, gece)

Ara not. Sayılar `reports/FP8_ara_durum.md` ve `results/` dosyalarındandır; final rapor `reports/FP8_2026-12-20.md`.

## 1. FP8 ve INT8'i aynı grafikte karıştırma

ModelOpt'un ONNX quantizer'ı çağrı başına tek `quantize_mode` alıyor, tek geçişte iki tip çıkmıyor. İki geçiş yerine **Q/DQ düzenleme** kullandım (`scripts/fp8_mix.py`):

- İki taban model aynı FP32 ONNX'ten ve aynı 500 train2017 görüntüsünden üretilir: FP8 (`scripts/fp8_quantize.py`) ve INT8 (D2'nin entropy-500 modeli). İkisinin Q/DQ'suz grafiği aynıdır; script bunu denetler.
- Her yapılandırmada hangi node'un hangi tipte kalacağı kümelerle verilir (backbone, attention MatMul'ları `self_attn/MatMul_3,4`, koordinat aritmetiği = D2 final'ın desenleri). `d2_derive.derive()` ile her tabandan o tipin modeli çıkarılır.
- Şablon Q/DQ'suz grafiktir. Her node girdilerini kendi tipinin modelinden okur; ilgili Q/DQ çifti scale'leriyle birlikte (önek `fp8__` / `int8__`) şablona kopyalanır. Scale'ler yeniden hesaplanmaz.
- Doğrulama: INT8 bölgesi D2 final ile aynı Q/DQ node'ları, aynı scale'ler ve aynı bağlantılarla çıktı; `fp8-full-coord` FP8 tabanla birebir aynı.
- **Sonuç:** `fp8-int8` ve `fp8-int8-fp16` için model üretildi ama **TensorRT engine'i kurulamadı**: "INT8 and FP8 mixed precision is allowed only when building network with kSTRONGLY_TYPED mode on Blackwell+ platforms". Hata 11.5.0.63'te ve 10.16.1.11'de aynı (RTX 4080 Ada). Kayıt: `results/FP8_build_failures.json`. Bu iki yapılandırma için yalnızca ONNX Runtime doğruluğu var, engine ve hız yok.

## 2. Calibration

- **FP8: max**, 500 COCO train görüntüsü (D2'nin listesi). ModelOpt 0.49.0'ın `quantize_mode=fp8` kod varsayılanı `entropy`, `max` değil. Ama FP8 akışı INT8 calibration yapıp scale'leri 448/127 ile çeviriyor ve `int8_to_fp8` docstring'i bunun yalnızca max calibration'lı modeller için geçerli olduğunu söylüyor (`modelopt/onnx/quantization/fp8.py`). Bu yüzden prompt'taki `max` seçildi, varsayılan farkı raporda belirtilecek.
- **INT8 kısımlar: entropy**, D2 final'ın scale'leri aynen.

## 3. Katman precision sayımı

`scripts/fp8_layers.py`, her engine'in `results/layers/<run_id>.json` dökümünden (engine inspector, DETAILED):

- Protokolün tensor-tipi sınıfları (`layer_precision_summary`).
- Hesap layer'ları (conv, gemm, fused MHA) kernel adından (`e4m3` = FP8) veya girdi/çıktı/constant tiplerinden FP8 / INT8 / FP16 / FP32 diye sayılır.
- Q/DQ koyduğum her Conv/MatMul/Gemm node'u metadata'sındaki `[ONNX Layer: ...]` adıyla bulunur; niyetlenen tipte kernel'e düşmediyse listelenir. Pointwise node'lar ayrı sayılır.

## 4. Şu ana kadar ve sıradaki adım

Yapılan:
- FP8 tabanı (640 ve 1920), 3 buildable yapılandırma × 3 build × 2 boyut, 640 ve 1920 TensorRT doğruluğu (FP16 ve INT8 D2 final aynı turda yeniden), 640 ONNX Runtime doğruluğu (5 model), 640 hız turu, 1920 hız turu (bitmek üzere).
- ONNX Runtime FP8 Q/DQ'yu çalıştırıyor; TensorRT ile fark en çok 0,09 puan, fused MHA hatası kalıbı yok.
- Hatalı iki build satırı "dirty" olduğu için `invalid` işaretlendi, temiz yeniden build edildi.

Sıradaki:
1. 1920 turu bitince tablolar (`scripts/fp8_report.py`).
2. Ek tanı, tek build, yalnızca doğruluk: `fp8-bb` ve `fp8-attn` (fp8-full ile fp8-fp16 arasındaki farkın backbone'dan mı attention'dan mı geldiğini ayırır) ve IProfiler ile blok süreleri.
3. Final rapor: `reports/FP8_2026-12-20.md`, en geç Pazar 08:00.
