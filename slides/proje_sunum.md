# 10 dakikalık sunum taslağı

> **Durum:** Gerçek koşular tamamlandı. AdaLoRA 20/20 epoch; IA³ 17/20'de
> early stopping (patience 4). Aşağıdaki tüm sayılar `results/logs/`,
> `results/metrics/` ve `results/predictions/` çıktılarından alınmıştır.
> Tahmini metrik yoktur.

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

## 4. Veri hattı ve eğitim — 1:15 (Salih)

- Gri görüntü → üç kanal → letterbox 224×224 → ImageNet normalizasyonu.
- Eğitimde letterbox sonrası flip, 180° rotasyon ve hafif parlaklık/kontrast
  augmentasyonu.
- Aynı split ve seed (42) ile IA³/AdaLoRA; AdamW, cosine + %5 warmup, label
  smoothing 0.1.
- Sınıflar dengeli olduğu için sampler yok; epoch örnekleri `shuffle=True` ile
  karıştırılır.
- Validation macro-F1 ile checkpoint seçimi; test yalnızca son değerlendirme.
- IA³: batch 32, grad accum 1; AdaLoRA: batch 16, grad accum 2. İkisinde de
  263 optimizer adımı/epoch, planlanan 5.260 adım.
- AMP overflow'da scheduler/allocator ilerletilmez; IA³'te 1, AdaLoRA'da 2
  optimizer adımı atlandı.
- Not: `src/data.py` ImageNet normalizasyonu kullanır; timm'in EVA-02
  varsayılanı CLIP normalizasyonudur. Bu fark sınırlılık olarak raporlanır.

Görsel: `scripts/prepare_whoi_data.py` → `scripts/train.py` →
`scripts/evaluate.py` akışı.

## 5. EVA-02 — 1:00 (Cankat)

- EVA-02 Base, timm 224 px varyantı: `eva02_base_patch14_224.mim_in22k`.
- ViT-B/14 mimarisi: 224×224 giriş, 14×14 patch (256 patch token + 1 sınıf
  token), 768 gizli boyut, 12 blok, 12 dikkat başlığı (başlık boyutu 64).
- Her blokta ayrı `attn.q_proj/k_proj/v_proj/proj` projeksiyonları ve SwiGLU
  MLP (768→2048→768: `mlp.fc1_g` kapı, `mlp.fc1_x` değer, `mlp.fc2` çıkış);
  MLP içinde 2048 boyutlu ek LayerNorm.
- Konum bilgisi RoPE + öğrenilebilir mutlak konum gömme ile verilir; son
  temsil `fc_norm` LayerNorm + ortalama havuzlama ile elde edilir.
- Ön eğitim: ImageNet-22K üzerinde öz-denetimli masked image modeling (MIM);
  EVA-CLIP öğretmeni; maskelenen bölgelerin dil hizalı görsel özellikleri
  negatif kosinüs benzerliği kaybıyla yeniden kurulur; etiket kullanılmaz.
- Timm model kartı: 85,8M parametre, 224×224 girişte 23,2 GMACs.
- Önceden eğitilmiş backbone dondurulur; 12 sınıflı öğrenilebilir head ve PEFT
  adaptörleri eğitilir (`src/models.py`).
- G1 smoke test doğrulaması altyapı testidir; gerçek sınıflandırma performansı
  değildir. Gerçek koşularda da aynı parametre sayıları ölçüldü.

## 6. IA³ — 1:00 (Cankat)

- Backbone ağırlıkları dondurulur; öğrenilebilir ölçek vektörleri ara
  aktivasyonlara uygulanır.
- Hedef modüller her blokta 7 lineer katman: `attn.q_proj`, `attn.k_proj`,
  `attn.v_proj`, `attn.proj`, `mlp.fc1_g`, `mlp.fc1_x`, `mlp.fc2`
  (12 blok × 7 = 84 katman); `modules_to_save=["head"]`, `task_type=None`.
- `feedforward_modules=["mlp.fc1_g", "mlp.fc1_x", "mlp.fc2"]`: FF ölçekleri
  girişe (1×768, 1×768, 1×2048), dikkat projeksiyonları çıkışa (768×1)
  uygulanır. Blok başına 6.656 adaptör parametresi; 79.872 adaptör + 9.228
  head = **89.100** eğitilebilir parametre.
- Gerçek koşuda **89.100 / 85.857.048** eğitilebilir parametre; oran
  **%0,1038**.
- Eğitim süresi **2.982 s** (49 dk 42 s); peak VRAM **5,365 GiB**.
- Validation macro-F1 epoch 13'te **0,9288** ile zirve yaptı; sonraki dört
  epoch'ta iyileşme olmadığı için epoch **17/20**'de early stopping.
- Test macro-F1: **0,9257**.

## 7. AdaLoRA — 1:00 (Cankat)

- LoRA'nın düşük-rank güncellemesi eğitimde dinamik rank bütçesiyle dağıtılır;
  aynı 84 hedef katman kullanılır.
- `init_r=12` → `target_r=8`; 84 katmanda toplam etkin rank 1008'den 672'ye
  iner (hedef bütçe). `total_step=5.260` için `tinit=526`, `tfinal=1.052`.
- Gerçek optimizer adımları önceden hesaplanır; her başarılı adım sonrası
  global-step ve rank dağılımı güncellenir.
- Gerçek koşuda **2.111.484 / 87.879.516** eğitilebilir parametre; oran
  **%2,4027**.
- Eğitim süresi **5.304 s** (88 dk 24 s); peak VRAM **3,108 GiB**.
- 20/20 epoch; en iyi validation macro-F1 epoch 16'da **0,9493**.
- Test macro-F1: **0,9457**.
- Neden daha yüksek? Yaklaşık **23,7 kat** daha fazla eğitilebilir parametre,
  düşük-rank A/B matrisleri + E ölçekleme vektörüyle daha ifade gücü yüksek
  güncelleme, 84 katmanda önem tabanlı dinamik rank dağıtımı ve 20/20 epoch
  (5.258 optimizer adımı; IA³ 17/20 ve 4.470 adım). Ancak parametre, epoch/adım
  ve öğrenme oranı (1e-3 vs 5e-4) bütçeleri eşit değildir.

## 8. Sonuçlar — 1:15 (Buse)

**Aynı 1.800 test görüntüsü, en iyi validation checkpoint'i**

| Yöntem | Epoch | Eğitilebilir param. | Test macro-F1 | Balanced acc. | Kappa |
| :--- | :--- | ---: | ---: | ---: | ---: |
| IA³ | 17/20 (early stop) | 89.100 | 0,9257 | 0,9267 | 0,9200 |
| AdaLoRA | 20/20 | 2.111.484 | **0,9457** | **0,9461** | **0,9412** |

- AdaLoRA − IA³ macro-F1 farkı: **+0,0201** (2,01 yüzde puanı).
- Bootstrap %95 GA: **[0,0098, 0,0297]**; McNemar **p = 0,000107**.
- AdaLoRA yaklaşık **23,7 kat** daha fazla eğitilebilir parametre ve
  **1,78 kat** daha uzun eğitim süresi kullanıyor.
- IA³ 17/20'de early stopping ile durdu; karşılaştırma eşit epoch bütçeli
  değildir. Bu, sonuç yorumunda açıkça belirtilir.
- Çıktı kaynakları: `results/tables/final_results.md`,
  `results/metrics/statistical_tests.json`,
  `results/figures/comparison_metrics.png`.

## 9. Grad-CAM ve hata analizi — 1:15 (Buse)

- Son blok `blocks[-1].norm1` üzerinden doğru/yanlış örnek görselleştirmesi.
- `results/figures/gradcam_ia3.png` ve `gradcam_adalora.png`.
- En zayıf sınıf her iki modelde de `Leptocylindrus`:
  IA³ F1 0,8100; AdaLoRA 0,8702.
- En sık karışmalar: `dino30 ↔ Thalassiosira`,
  `Leptocylindrus ↔ Rhizosolenia/Cerataulina/Guinardia_delicatula`.
- IA³'te `dino30 → Thalassiosira` 16, `Leptocylindrus → Rhizosolenia` 14;
  AdaLoRA'da aynı çiftler 15 ve 8.
- CAM modelin baktığı bölgeye dair ipucu verir; nedensellik kanıtı değildir.
- Tam sınıf tabloları: `results/tables/classification_report_*.csv`,
  `results/tables/error_analysis_*.csv`.
- Hata galerisi: `results/figures/error_gallery_ia3.png` /
  `results/figures/error_gallery_adalora.png`.
- AdaLoRA rank bütçesi: 1008 → 672 (epoch 17;
  `results/figures/adalora_rank_budget.png`). 

## 10. Sonuç ve gelecek iş — 0:30 (Yusuf)

- AdaLoRA test macro-F1'de 2,01 pp önde; ancak 23,7 kat daha fazla
  eğitilebilir parametre ve 1,78 kat daha uzun süreyle.
- IA³, çok daha küçük bütçeyle 0,9257 macro-F1'e ulaşan güçlü bir
  parametre-verimliliği alternatifi.
- Sınırlılıklar: küçük mirror, lisans belirsizliği, grup metadata'sı eksikliği,
  tek seed, IA³'ün 17/20'de erken durması, eşit olmayan parametre/epoch/adım
  bütçesi ve öğrenme oranları, ImageNet vs CLIP normalizasyon farkı,
  dış doğrulamanın olmaması.
- Gelecek iş: IA³'yü 20 epoch'a tamamlamak, AdaLoRA bütçesini IA³'e
  yaklaştırmak, çoklu seed, tam koleksiyon ve grup-bazlı split, bağımsız veri
  kaynağında dış doğrulama, CLIP normalizasyonuyla karşılaştırma.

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
