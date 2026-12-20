# 10 dakikalık sunum taslağı

> **Durum:** Gerçek koşular tamamlandı. AdaLoRA 20/20 epoch; IA³ 17/20'de
> early stopping (patience 4). Aşağıdaki tüm sayılar `results/logs/`,
> `results/metrics/` ve `results/predictions/` çıktılarından alınmıştır.
> Tahmini metrik yoktur. Sunum geri bildirimi sonrası slayt 4–9 yeniden
> düzenlenmiştir; figürler `scripts/generate_slide_figures.py` ile gerçek
> çıktılardan üretilir.

## 1. Başlık — 0:20 (Yusuf)

**Bulut Altı Biyo-İndikatör Analizi**  
EVA-02 üzerinde IA³ ve AdaLoRA ile fitoplankton sınıflandırması  
Ekip: Eyüp Cankat Sümer · Buse Gündüz · Salih Emre Kesici · Yusuf Karaman

Konuşma: “Bu projede, mikroskop görüntülerinden 12 fitoplankton sınıfını
sınıflandırmak için büyük bir görsel temel modeli iki hafif adaptör
yaklaşımıyla uyarlıyoruz ve aynı test kümesinde karşılaştırıyoruz.”

## 2. Motivasyon — 0:40 (Yusuf)

- Fitoplankton ekosistem ve su kalitesi gözlemlerinde önemlidir.
- Görsel sınıflandırma, uzman incelemesini destekleme potansiyeline sahiptir.
- Benzer türler ince morfolojik ayrımlar gerektirir.
- Tam fine-tuning pahalıdır; parametre-verimli uyarlama aranır.

Konuşma notu: Model, laboratuvar uzmanının yerine geçen bir karar sistemi olarak
sunulmayacak; araştırma prototipidir.

## 3. Veri ve sınırlılıklar — 1:15 (Salih)

- WHOI Annotated Plankton Images; küçük HF mirror.
- Seçilen 12 etiket, hash tekilleştirme ve seed-42 stratified split.
- 12.000 görüntü; taramada 0 duplicate ve 0 bozuk örnek.
- Train/validation/test: 8.400 / 1.800 / 1.800; her sınıf 700/150/150.
- Split'ler arasında kaynak indeks veya SHA-256 çakışması yok.
- `source_split` alanı HF kaynağını gösterir; yeni `split` alanı
  train/validation/test bölümüdür.
- Çıktılar: `data/manifest.csv`, `data/splits.csv`,
  `results/figures/eda_class_distribution.png`.
- Mirror lisans/erişim koşulları ve kaynak veri ilişkisi ayrıca teyit edilmeli.
- Grup/cruise metadata'sı olmadığından grup bazlı sızıntı kontrolü garanti değil.

Görsel: `results/figures/eda_class_distribution.png`.

## 4. Veri hattı, validation ve eğitim protokolü — 1:15 (Salih)

- Gri görüntü → üç kanal → letterbox 224×224 → ImageNet normalizasyonu.
- Eğitimde letterbox sonrası yatay/dikey çevirme, 180° rotasyon ve hafif
  parlaklık/kontrast (±0,15) uygulanır.
- **“Gradient augmentation” değil:** Ayrı bir gradient augmentation işlemi yok.
  Kastedilen eğitim girdilerine **online veri augmentasyonu**; validation ve
  test'e uygulanmaz.
- **Validation:** 1.800 görüntü (150/sınıf); yalnızca letterbox + ImageNet
  normalizasyonu. Checkpoint validation macro-F1 ile seçilir (IA³ epoch 13:
  0,9288; AdaLoRA epoch 16: 0,9493); test 1.800 görüntüde yalnızca son
  değerlendirme.
- **Batch / gradient accumulation:** IA³ 32 × 1; AdaLoRA 16 × 2. Her mini-batch
  16, gradyanlar 2 adım biriktirilip tek optimizer adımı atılır; etkin batch 32.
  Amaç AdaLoRA'da T4 belleğinde kalmak. İkisinde de 263 adım/epoch
  (8.400 / 32 = 262,5 → 263), planlanan 5.260 adım.
- **Optimizasyon:** AdamW; öğrenme oranı IA³ 1e-3, AdaLoRA 5e-4; weight decay
  0,01; cosine decay + %5 warmup; label smoothing 0,1; gradient clip 1,0; AMP
  açık. LR farkı yöntem bazlı seçildi, tarama yapılmadı → sınırlılık.
- Sınıflar dengeli (700/150/150) → sampler yok, `shuffle=True`. AMP overflow'da
  scheduler/allocator ilerletilmez; IA³'te 1, AdaLoRA'da 2 optimizer adımı
  atlandı (`global_step` 4.470 vs 5.258).
- Not: `src/data.py` ImageNet normalizasyonu kullanır; timm'in EVA-02
  varsayılanı CLIP normalizasyonudur. Bu fark sınırlılık olarak raporlanır.

Slayt görseli: chevron veri hattı + protokol/validation kartı + batch/gradient
accumulation tablosu (`scripts/build_slides.py`).

## 5. EVA-02 mimarisi ve adaptasyon — 1:00 (Cankat)

- Model: `eva02_base_patch14_224.mim_in22k` (ViT-B/14), 224×224 giriş.
- Akış: görüntü → 14×14 patch (224/14 = 16 → 16×16 = 256 patch token + 1
  `[CLS]` = 257 token) → doğrusal gömme (her token 768 boyut) → 12 transformer
  bloğu → `fc_norm` LayerNorm + ortalama havuzlama → 768 boyutlu görüntü
  temsili → 12 sınıflı head (768 → 12, 9.228 parametre).
- **768 boyut ne demek?** Her token için 768 sayılık temsil vektörü. Dikkatte
  768 = 12 baş × 64; SwiGLU MLP 768 → 2048 → 768 genişletip geri indirir;
  head 768 → 12 çıktı üretir.
- Her blokta ayrı `attn.q_proj/k_proj/v_proj/proj` ve SwiGLU MLP
  (`mlp.fc1_g` kapı, `mlp.fc1_x` değer, `mlp.fc2` çıkış; MLP içi 2048 boyutlu
  LayerNorm). Konum: RoPE + öğrenilebilir mutlak konum gömme.
- Ön eğitim: ImageNet-22K'da etiketsiz masked image modeling (MIM); EVA-CLIP
  öğretmeni; negatif kosinüs kaybı. Timm model kartı: 85,8M parametre,
  224×224'te 23,2 GMACs.
- **Hangi adaptasyon?** Gövde dondurulur; yalnızca adaptörler (IA³ veya
  AdaLoRA) + 12 sınıflı head eğitilir. Hedef her blokta 7 lineer katman:
  `attn.q_proj/k_proj/v_proj/proj` + `mlp.fc1_g/fc1_x/fc2`; 12×7 = 84 katman.
- Gerçek koşular: IA³ toplam 85.857.048 (eğitilebilir 89.100), AdaLoRA toplam
  87.879.516 (eğitilebilir 2.111.484). G1 smoke testi altyapı doğrulamasıdır;
  performans göstergesi değildir.

Görsel: `results/figures/architecture_eva02.png`.

## 6. IA³ — 1:00 (Cankat)

- Backbone ağırlıkları dondurulur; öğrenilebilir ölçek vektörleri ara
  aktivasyonlara element-wise çarpılır: `h ← ℓ ⊙ h`.
- Dikkat projeksiyonları (`attn.q_proj/k_proj/v_proj/proj`): ölçek çıkışa
  uygulanır, şekil `768×1`; formül `y′ = ℓ_attn ⊙ (W x)`.
- Feedforward (`mlp.fc1_g`, `mlp.fc1_x`, `mlp.fc2`): ölçek girişe uygulanır;
  şekiller `1×768`, `1×768`, `1×2048`; formül `y = W (ℓ_ff ⊙ x)`.
  `feedforward_modules=["mlp.fc1_g", "mlp.fc1_x", "mlp.fc2"]`; 84 katman;
  `modules_to_save=["head"]`, `task_type=None`.
- Blok başına 6.656 adaptör; 12 × 6.656 = 79.872 adaptör + 9.228 head =
  **89.100** eğitilebilir parametre. Oran: **89.100 / 85.857.048 = %0,1038**.
- Gerçek koşu: eğitim **2.982 s** (49 dk 42 s; AdaLoRA'dan **1,78×** kısa),
  peak VRAM **5,365 GiB** (mikro-batch 32).
- Validation macro-F1 epoch 13'te **0,9288** ile zirve; 4 epoch plato →
  epoch **17/20**'de early stopping (patience 4). Test macro-F1 **0,9257**
  (validasyona göre −0,32 pp).
- Optimizasyon: AdamW, lr **1e-3**, weight decay 0,01, cosine + %5 warmup,
  label smoothing 0,1, AMP.

Görsel: `results/figures/ia3_mechanism.png`.

## 7. AdaLoRA — 1:00 (Cankat)

- **Matematik:** `W = W₀ + ΔW`, `ΔW = P Λ Q`; `W₀` dondurulmuş, `P` (d₁×r),
  `Λ = diag(λ)` (r×r), `Q` (r×d₂). PEFT uygulamasında `A`, `E` (λ), `B`
  üçlüsüne karşılık gelir.
- **Önem skoru:** `s_i = |λ_i| · (‖∂L/∂P_i‖² + ‖∂L/∂Q_i‖²)`; EMA ile
  yumuşatılır. **Diklik düzenleyicisi:** `R(P,Q) = ‖PᵀP − QᵀQ‖_F²`; toplam
  kayıp `L + γ·R(P,Q)`. Düşük skorlu rank'ler maskelenir.
- **Rank bütçesi:** Aynı 84 katman; `init_r=12 → target_r=8`; toplam
  `84×12=1008 → 84×8=672`. `total_step=5.260` için `tinit=526` (ilk %10),
  `tfinal=1.052` (son %20); dağıtım 526–4.208 arasında, maske her
  `deltaT=10` adımda.
- **Gerçek rank logu (epoch bazlı):** epoch 1–3 `1008`; epoch 4 `883`
  (min 3, geçici maske); epoch 5–10 `1008`; epoch 11 `687` (min 0, geçici
  maske); epoch 12–16 `1008`; epoch 17–20 `672` (min 0, max 12).
- **Katman bazlı rank yok:** Eğitim logunda yalnızca epoch bazlı toplam ve
  min–max kaydedildi; katman bazlı rank dağılımı repoda yoktur, bu yüzden
  katman bazlı grafik çizilmedi ve değer uydurulmadı. Görülebildiği kadarıyla
  bazı katmanların rank'i 0'a inebiliyor, en yüksek 12.
- Gerçek koşu: **2.111.484 / 87.879.516** eğitilebilir parametre (%2,4027);
  IA³'ün **23,7×**'i. Eğitim **5.304 s** (88 dk 24 s), peak VRAM
  **3,108 GiB** (mikro-batch 16 × 2).
- 20/20 epoch (5.258 optimizer adımı); en iyi validation macro-F1 epoch 16'da
  **0,9493**; test macro-F1 **0,9457**. Logdaki `early_stopped=true` bayrağı
  patience'ın son epoch'ta dolmasından kaynaklanır; erken durma değildir.
- Optimizasyon: AdamW, lr **5e-4**, weight decay 0,01, cosine + %5 warmup,
  label smoothing 0,1, grad clip 1,0, AMP; `lora_alpha=16`,
  `lora_dropout=0.05`.
- Neden daha yüksek? 23,7× parametre, düşük-rank A/B + E ile daha ifade gücü
  yüksek güncelleme, 84 katmanda önem tabanlı rank dağıtımı ve 20/20 epoch
  (IA³ 17/20, 4.470 adım). Ancak parametre, epoch/adım ve LR bütçeleri eşit
  değildir; nedensel yorum yapılmaz.

Görsel: `results/figures/adalora_math_rank.png`.

## 8. Sonuçlar — 1:15 (Buse)

**Aynı 1.800 test görüntüsü, en iyi validation checkpoint'i**

| Yöntem | Epoch | Eğitilebilir param. | Test macro-F1 | Balanced acc. | Kappa |
| :--- | :--- | ---: | ---: | ---: | ---: |
| IA³ | 17/20 (early stop) | 89.100 | 0,9257 | 0,9267 | 0,9200 |
| AdaLoRA | 20/20 | 2.111.484 | **0,9457** | **0,9461** | **0,9412** |

- **Neden bu metrikler?** Accuracy genel doğru oranı; **macro-F1 (ana metrik)**
  12 sınıf F1'inin eşit ağırlıklı ortalaması; balanced accuracy recall ortalaması;
  Cohen's kappa şans düzeltmeli uyum. Sınıf bazlı precision/recall/F1 ayrıca
  raporlanır.
- **Sınıf bazlı F1 (IA³ → AdaLoRA):** Thalassionema 0,9900 → 0,9967;
  Chaetoceros_didymus_flagellate 0,9833 → 0,9832; Cylindrotheca 0,9732 →
  0,9867; Prorocentrum 0,9615 → 0,9770; Chaetoceros 0,9605 → 0,9642; pennate
  0,9290 → 0,9495; Cerataulina 0,9200 → 0,9205; Guinardia_delicatula 0,9295 →
  0,9515; Thalassiosira 0,8954 → 0,9121; Rhizosolenia 0,8784 → 0,9369;
  dino30 0,8772 → 0,9003; Leptocylindrus 0,8100 → 0,8702.
- AdaLoRA − IA³ macro-F1 farkı: **+0,0201** (2,01 yüzde puanı).
- **Bootstrap:** Aynı 1.800 görüntü üzerinde eşleştirilmiş (paired) yeniden
  örnekleme; normallik varsayımı yok; 1.000 örnek, seed 42; %95 GA
  **[0,0098; 0,0297]** (sıfırı içermiyor). Kaynaklar: Efron & Tibshirani (1993),
  *An Introduction to the Bootstrap*; Dietterich (1998); McNemar (1947).
- **McNemar:** 15,013; p = 0,000107. Tablo: ikisi doğru 1.647; IA³ doğru /
  AdaLoRA yanlış 21; IA³ yanlış / AdaLoRA doğru 56; ikisi de yanlış 76.
- AdaLoRA yaklaşık **23,7×** eğitilebilir parametre ve **1,78×** eğitim süresi
  kullanıyor. IA³ 17/20'de (4.470 adım), AdaLoRA 20/20'de (5.258 adım);
  karşılaştırma eşit bütçeli değildir.
- Çıktı kaynakları: `results/tables/final_results.md`,
  `results/metrics/statistical_tests.json`,
  `results/figures/class_f1_comparison.png`.

Görsel: `results/figures/class_f1_comparison.png`.

## 9. Hata analizi ve iyileştirme önerileri — 1:15 (Buse)

- Solda IA³, sağda AdaLoRA test konfüzyon matrisleri (satır gerçek, sütun
  tahmin; her sınıf 150 görüntü). Toplam doğru: IA³ 1.668/1.800 (132 hata),
  AdaLoRA 1.703/1.800 (97 hata).
- Sınıf numaraları: 1 Thalassionema, 2 Thalassiosira, 3 Cylindrotheca,
  4 Prorocentrum, 5 Cerataulina, 6 pennate, 7 Leptocylindrus, 8 Chaetoceros,
  9 dino30, 10 Chaetoceros_didymus_flagellate, 11 Guinardia_delicatula,
  12 Rhizosolenia.
- **En sık 7 karışma (IA³ / AdaLoRA):** dino30 → Thalassiosira 16 / 15;
  Leptocylindrus → Rhizosolenia 14 / 8; Leptocylindrus → Cerataulina 8 / 10;
  Thalassiosira → dino30 9 / 7; Rhizosolenia → Leptocylindrus 10 / 5;
  Leptocylindrus → Guinardia_delicatula 7 / 7; dino30 → Prorocentrum 9 / 3.
- **En zayıf sınıf Leptocylindrus:** IA³ precision 0,8760, recall 0,7533,
  F1 0,8100; AdaLoRA precision 0,9185, recall 0,8267, F1 0,8702.
  Rhizosolenia F1 0,8784 → 0,9369; dino30 0,8772 → 0,9003; Thalassiosira
  0,8954 → 0,9121.
- Grad-CAM ek görsellerde (`results/figures/gradcam_ia3.png`,
  `gradcam_adalora.png`); hedef katman `blocks[-1].norm1`; yerelleştirme
  ipucudur, nedensellik kanıtı değildir.
- **Performans iyileştirme önerileri:**
  1. Bütçeyi eşitle: IA³'yü 20 epoch'a tamamla; aynı epoch/adım ve LR taraması.
  2. Normalizasyonu düzelt: EVA-02'nin beklediği CLIP mean/std ile yeniden eğit;
     ImageNet normalizasyonuyla karşılaştır.
  3. Zor sınıflara odaklan: Leptocylindrus, Rhizosolenia ve dino30 için daha
     fazla örnek/çözünürlük, hedefli augmentasyon ve sınıf bazlı hata analizi.
  4. Genellemeyi test et: en az 3 seed, grup-bazlı split, dış veri doğrulaması;
     full fine-tuning ve sabit ranklı LoRA baseline'ları.
- Tam sınıf tabloları: `results/tables/classification_report_*.csv`,
  `results/tables/error_analysis_*.csv`.

Görseller: `results/figures/confusion_side_by_side.png`,
`results/figures/error_patterns.png`.

## 10. Sonuç ve gelecek iş — 0:30 (Yusuf)

- AdaLoRA test macro-F1'de 2,01 pp önde; ancak 23,7 kat daha fazla
  eğitilebilir parametre ve 1,78 kat daha uzun süreyle.
- IA³, çok daha küçük bütçeyle 0,9257 macro-F1'e ulaşan güçlü bir
  parametre-verimliliği alternatifi.
- Sınırlılıklar: küçük mirror, lisans belirsizliği, grup metadata'sı eksikliği,
  tek seed, IA³'ün 17/20'de erken durması, eşit olmayan parametre/epoch/adım
  bütçesi ve öğrenme oranları, ImageNet vs CLIP normalizasyon farkı,
  dış doğrulamanın olmaması, katman bazlı rank logunun tutulmamış olması.
- Gelecek iş: IA³'yü 20 epoch'a tamamlamak, eşit bütçeli karşılaştırma, çoklu
  seed, tam koleksiyon ve grup-bazlı split, bağımsız veri kaynağında dış
  doğrulama, CLIP normalizasyonuyla karşılaştırma, full fine-tuning ve sabit
  ranklı LoRA baseline'ları.

## Prova / son kontrol

- Süre toplamı 10:00; her ekip üyesi kendi kod/teori alanını sunar.
- Slayt değerleri tek kaynaklı JSON/CSV dosyalarıyla eşleşir:
  `results/logs/*_whoi.json`, `results/metrics/*_test.json`,
  `results/metrics/statistical_tests.json`.
- IA³'ün 17/20 early-stop olduğu ve AdaLoRA'nın 20/20 tamamlandığı slaytta
  açıkça söylenir; "eşit bütçeli karşılaştırma" ifadesi kullanılmaz.
- Test tahminlerinin tamamı `data/splits.csv` içindeki `split=test` satırlarıyla
  eşleşir; train/validation ile kaynak veya hash çakışması yoktur.
- Checkpoint'ler repoda yoktur; log, metrik, tahmin, tablo ve figürler
  `results/` altında izlenir.
- Katman bazlı AdaLoRA rank geçmişi loglanmadığı için yalnızca gerçek epoch
  bazlı toplam ve min–max değerleri gösterilir; uydurma değer yoktur.
