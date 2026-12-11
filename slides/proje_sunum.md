# 10 dakikalık sunum taslağı

> **Taslak durumundadır.** Gerçek WHOI eğitim ve test sonuçları üretilmeden
> sonuç slaytı ve nihai PPT/PDF tamamlanamaz. Köşeli parantezli alanları yalnızca
> `results/metrics/` ve `results/tables/` çıktılarıyla doldurun.

## 1. Başlık — 0:20 (Yusuf)

**Bulut Altı Biyo-İndikatör Analizi**  
EVA-02 üzerinde IA³ ve AdaLoRA ile fitoplankton sınıflandırması  
Ekip: Cankat · Salih · Buse · Yusuf

Konuşma: “Bu projede, mikroskop görüntülerinden 12 fitoplankton sınıfını
sınıflandırmak için büyük bir görsel temel modeli iki hafif adaptör yaklaşımıyla
uyarlıyoruz.”

## 2. Motivasyon — 0:40 (Yusuf)

- Fitoplankton ekosistem ve su kalitesi gözlemlerinde önemlidir.
- Görsel sınıflandırma, uzman incelemesini destekleme potansiyeline sahiptir.
- Benzer türler ince morfolojik ayrımlar gerektirir.

Konuşma notu: Model, laboratuvar uzmanının yerine geçen bir karar sistemi olarak
sunulmayacak; araştırma prototipidir.

## 3. Veri ve sınırlılıklar — 1:15 (Salih)

- WHOI Annotated Plankton Images; küçük HF mirror.
- Seçilen 12 etiket, hash tekilleştirme ve seed-42 stratified split.
- 12.000 görüntü; taramada 0 duplicate ve 0 bozuk örnek.
- Train/validation/test: 8.400 / 1.800 / 1.800; her sınıf 700/150/150.
- Çıktılar: `data/manifest.csv`, `data/splits.csv`,
  `results/figures/eda_class_distribution.png`.
- Mirror lisans/erişim koşulları ve kaynak veri ilişkisi ayrıca teyit edilmeli.
- Grup/cruise metadata'sı olmadığından grup bazlı sızıntı kontrolü garanti değil.

Görsel: `results/figures/eda_class_distribution.png`.

## 4. Veri hattı ve eğitim — 1:15 (Salih)

- Gri görüntü → üç kanal → letterbox 224×224 → ImageNet normalizasyonu.
- Eğitimde letterbox sonrası flip, 180° rotasyon ve hafif parlaklık/kontrast augmentasyonu.
- Aynı split ve seed ile IA³/AdaLoRA; AdamW, cosine + warmup, label smoothing.
- Sınıflar dengeli olduğu için sampler yok; epoch örnekleri `shuffle=True` ile karıştırılır.
- Validation macro-F1 ile checkpoint seçimi; test yalnızca son değerlendirme.

Görsel: `scripts/prepare_whoi_data.py` → `scripts/train.py` →
`scripts/evaluate.py` akışı.

## 5. EVA-02 — 1:00 (Cankat)

- EVA-02 Base, timm 224 px varyantı.
- Önceden eğitilmiş backbone ve 12 sınıflı öğrenilebilir classification head.
- PEFT fabrikası: `src/models.py`.
- G1 smoke test doğrulaması altyapı testidir, gerçek sınıflandırma performansı
  değildir.

## 6. IA³ — 1:00 (Cankat)

- Backbone ağırlıkları dondurulur.
- Öğrenilebilir ölçek vektörleri ara aktivasyonlara uygulanır.
- G1 smoke testte 89.100 eğitilebilir parametre; oran %0.1038.
- Bu değer model yapısına ait ölçümdür; WHOI sonuç metriği değildir.

## 7. AdaLoRA — 1:00 (Cankat)

- LoRA'nın düşük-rank güncellemesi eğitimde dinamik rank bütçesiyle dağıtılır.
- Gerçek optimizer adımları önceden hesaplanır; her adım sonrası global-step
  güncellemesi yapılır.
- G1 smoke testte 2.111.484 eğitilebilir parametre; hedef etkin rank toplamı
  672 doğrulanmıştır.
- AdaLoRA ve IA³ parametre bütçeleri eşit değildir; tabloda açıkça raporlanır.

## 8. Sonuçlar — 1:15 (Buse)

Bu slayt, iki gerçek eğitim koşusu tamamlanınca aşağıdaki çıktılardan
oluşturulmalıdır:

- Test macro-F1, balanced accuracy, Cohen's kappa.
- Validation eğrileri ve eğitim/peak VRAM maliyeti.
- Eşleştirilmiş McNemar p-değeri ve macro-F1 farkı bootstrap %95 GA.
- Çıktı kaynakları: `results/tables/final_results.md`,
  `results/metrics/statistical_tests.json`.

**Şu an sonuçlar bekleniyor.** Sayı veya “hangi yöntem kazandı” iddiası
eklemeyin.

## 9. Grad-CAM ve hata analizi — 1:15 (Buse)

- Son blok `blocks[-1].norm1` üzerinden doğru/yanlış örnek görselleştirmesi.
- `results/figures/gradcam_ia3.png` ve `gradcam_adalora.png`.
- En sık karışan sınıf çiftleri ve görsel kalitesi ayrıca incelenmeli.
- CAM modelin baktığı bölgeye dair ipucu verir; nedensellik kanıtı değildir.

## 10. Sonuç ve gelecek iş — 0:30 (Yusuf)

- Sonuç cümlesi gerçek metrikler üretildikten sonra eklenecek.
- Sınırlılıklar: küçük mirror, lisans belirsizliği, grup metadata'sı eksikliği,
  sınırlı hesaplama ve dış doğrulamanın olmaması.
- Gelecek iş: birden çok seed, tam koleksiyon ve grup-bazlı split, bağımsız veri
  kaynağında dış doğrulama.

## Prova / son kontrol

- Süre toplamı 10:00; her ekip üyesi kendi kod/teori alanını sunar.
- Slayt değerleri tek kaynaklı JSON/CSV dosyalarıyla eşleşir.
- Her iki yöntem ve test tahminleri mevcut değilse sonuç slaytı yayımlanmaz.
