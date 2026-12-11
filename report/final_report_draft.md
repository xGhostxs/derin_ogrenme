# Bulut Altı Biyo-İndikatör Analizi
## EVA-02 üzerinde IA³ ve AdaLoRA ile fitoplankton sınıflandırması

**Durum:** Deney sonuçları bekleniyor. Bu taslakta gerçek veri eğitimiyle ölçülmemiş hiçbir metrik raporlanmamıştır.

## Özet

Bu çalışma, WHOI-Plankton görüntülerinden seçilecek 12 fitoplankton sınıfını EVA-02-Base görsel temel modeli üzerinde sınıflandırmayı ve IA³ ile AdaLoRA parametre-verimli uyarlama yöntemlerini karşılaştırmayı hedefler. Karşılaştırma aynı sabitlenmiş train/validation/test bölümlerinde yapılacak; model seçimi validation macro-F1 ile, nihai performans raporlaması ise yalnızca test bölümüyle gerçekleştirilecektir. Model fabrikası ve adaptersız verideki G1 arayüz doğrulaması tamamlanmıştır. Gerçek WHOI eğitim koşuları ve test metrikleri henüz üretilmediğinden, bu taslakta sonuç iddiası yer almamaktadır.

## 1. Giriş

Fitoplankton toplulukları sucul ekosistemlerde birincil üretim ve su kalitesiyle ilişkilidir. Mikroskopi görüntülerinden tür sınıflandırması, manuel incelemeyi destekleyebilecek bir görsel sınıflandırma problemidir. Benzer görünümlü plankton sınıfları, küçük morfolojik ayrıntılara dayalı fine-grained ayrım gerektirir.

Bu projede önceden eğitilmiş EVA-02-Base görsel temsilinin sınırlı sayıda öğrenilebilir parametreyle uyarlanması incelenmektedir. IA³ aktivasyonları öğrenilebilir vektörlerle ölçekler. AdaLoRA ise düşük-rank güncelleme bütçesini eğitim sırasında katmanlar arasında dinamik olarak dağıtır. Amaç, aynı veri protokolünde yöntemleri performans ve eğitilebilir parametre sayısı yönünden karşılaştırmaktır.

## 2. Veri ve etik/lisans notu

Birincil kaynak WHOI Annotated Plankton Images koleksiyonudur (Sosik ve Woods Hole Oceanographic Institution, DOI: [10.1575/1912/7341](https://doi.org/10.1575/1912/7341)); işlenebilir küçük ayna `nf-whoi/whoi-plankton-small` Hugging Face veri kümesidir. Aynanın lisans ve erişim şartları rapor tesliminden önce ayrıca teyit edilmelidir; kaynak deponun lisansı ile aynanın lisansını özdeş kabul etmeyin.

Ön hazırlık betiği dışlama listesindeki genel/karışık etiketleri çıkardıktan sonra aynadaki en sık görülen 12 sınıfı seçer. Ayna sınıf başına en fazla 1.000 görüntü içerdiğinden seçilen 12 sınıfın her birinde 1.000 görüntü vardır; bu, daha geniş WHOI popülasyonunun sınıf dağılımını temsil ettiği iddiası değildir. Betik bozuk örnekleri işaretler, seçili görüntüleri piksel hash'i ile tekilleştirir ve boyut, kanal modu, gri-ton parlaklık/kontrast istatistiklerini kaydeder. Yeniden taranan 12.000 görüntünün tümü `L` modundadır; bozuk görüntü, birebir duplicate ve farklı etiketli exact-hash çakışması sayısı sıfırdır. Seed 42 ile sınıf-stratified bölme 8.400 train, 1.800 validation ve 1.800 test örneği içeriyor; her sınıfta sırasıyla 700/150/150 görüntü var. Dondurulan split dosyasının SHA-256 değeri `501a5c304549ee6b5b3e2e9b81941c45732d093e572beb06a9ec85f11d1ee205` (LF satır sonları; `.gitattributes` ile sabitlenir). Sonuçlar `data/manifest.csv`, `data/class_names.json`, `data/splits.csv` dosyalarından doğrulanabilir.

WHOI aynasında cruise/ROI grup metadata'sı bulunmadığından örnek/grup bazlı bölme garantisi verilemez. Görüntü hash'i aynı görselin birden çok bölüme girmesini engeller; bunun ötesindeki ilişkili örnek sızıntısı olası bir sınırlılıktır, gerçekleştiği bu çalışma ile gösterilmemiştir. Farklı etiketle yinelenen birebir hash'ler olası etiket uyuşmazlığı sinyali olarak sayılır; bu kontrol görsel uzman incelemesinin yerini tutmaz.

## 3. Yöntem

### 3.1 Ön işleme

Görüntüler gri tona dönüştürülerek üç kanala çoğaltılır ve ImageNet ortalama/standart sapmasıyla normalize edilir. Tüm görüntüler en-boy oranı korunarak letterbox ile 224×224'e getirilir: uzun kenar 224 piksele ölçeklenir, kısa kenar siyah dolgu ile tamamlanır ve hiçbir kenar kırpılmaz. Eğitimde letterbox sonrası yatay/dikey çevirme, 180 dereceye kadar döndürme ve hafif parlaklık/kontrast değişimi uygulanır; validation ve test yalnızca letterbox ve normalizasyon kullanır. Bölme, augmentasyondan önce yapılır.

### 3.2 Model ve uyarlama

Timm `eva02_base_patch14_224.mim_in22k` sınıflandırma başlığı 12 sınıfa göre kurulur. PEFT modeli IA³ veya AdaLoRA adapter ile sarar; `head` eğitimde açık tutulur. G1 Colab T4 arayüz testinde IA³ için 89.100, AdaLoRA için 2.111.484 eğitilebilir parametre gözlenmiştir. Bu değerler yalnızca model yapılandırması/smoke testine aittir; WHOI üzerinde eğitim başarısı değildir.

AdaLoRA'da `total_step`, optimizer adımlarından hesaplanır ve her başarılı optimizer güncellemesinden sonra artan global step ile rank bütçesi güncellenir.

### 3.3 Eğitim ve adil karşılaştırma

Her yöntem aynı seed, split ve preprocessing protokolünü kullanır; cuDNN deterministik ve benchmark kapalıdır. Hiperparametreler `configs/ia3.yaml` ve `configs/adalora.yaml` içindedir. Optimizer AdamW; scheduler cosine decay ve %5 warmup; kayıp label smoothing=0.1 olan cross-entropy'dir. Seçilen eğitim kümesinde sınıfların her birinde 700 örnek vardır; bu dengeli alt kümede sınıf ağırlığı veya `WeightedRandomSampler` kullanılmaz, epoch örnekleri `shuffle=True` ile karıştırılır. Bu nedenle “dengesizlik çözümü”, ayna ve sınıf seçimiyle oluşturulan dengeli 12 sınıflı alt kümeyle sınırlıdır. Best checkpoint validation macro-F1 ile seçilir; AdaLoRA early stopping, final rank bütçesi ayırma eşiğinden önce yapılmaz. AMP overflow nedeniyle atlanan optimizer adımında scheduler ve AdaLoRA allocator ilerletilmez; atlanan adım sayısı kaydedilir.

Her koşu config, split ve kaynak kod SHA-256 değerleri, Git commit ve dirty durumu, epoch logları, resume boyunca biriktirilen eğitim süresi/peak CUDA VRAM, test tahmini ve checkpoint kaydeder. Kısa `--max-per-class` denemeleri yalnızca pipeline doğrulamasıdır ve nihai test sonucu olarak sunulmamalıdır.

### 3.4 Metrikler ve açıklanabilirlik

Birincil ölçüt macro-F1'dir. Accuracy, balanced accuracy, Cohen's kappa ve sınıf bazlı precision/recall/F1 da raporlanır. Aynı test örneklerindeki iki model tahminine McNemar testi uygulanır; macro-F1 farkı için eşleştirilmiş bootstrap %95 güven aralığı hesaplanır. Son ViT bloğundaki `norm1` katmanı Grad-CAM hedefi olarak kullanılır. Grad-CAM görsel yerelleştirme ipucudur; nedensellik kanıtı değildir.

## 4. Deneysel sonuçlar

**Bu bölüm, IA³ ve AdaLoRA tam koşuları tamamlanana kadar boş bırakılmalıdır.** Güncel değerleri `results/logs/`, `results/metrics/` ve `results/tables/final_results.md` dosyalarından alın. Rapor/sunum için sonuçları elle tahmin etmeyin.

| Yöntem | Eğitilebilir parametre | Parametre % | Eğitim süresi | Peak VRAM | Val macro-F1 | Test macro-F1 | Balanced accuracy | Cohen's kappa |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IA³ | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor |
| AdaLoRA | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor | Bekleniyor |

Paired istatistik tablosu: `results/metrics/statistical_tests.json` oluştuğunda McNemar p-değeri, bootstrap fark aralığı ve test örnek sayısını buraya aktarın.

## 5. Sınırlılıklar

1. Küçük HF mirror, orijinal WHOI arşivinin tamamını temsil etmeyebilir.
2. Mirror lisansı/erişim koşulları ve aynanın veri dönüşümleri doğrulanmalıdır.
3. Grup/cruise metadata'sı yoktur; hash deduplication tüm ilişkili örnek sızıntısını dışlamaz.
4. 12 sınıfa ve tek seed'e dayalı karşılaştırma tüm plankton topluluklarına genellenemez.
5. Grad-CAM açıklamaları nedensel değildir ve modelin gerçek biyolojik gerekçesini tek başına kanıtlamaz.
6. G1 smoke testleri ve CPU resume doğrulamaları gerçek veriyle sınırlı küçük altyapı kontrolleridir; pretrained tam eğitim sonucu değildir. Sınıf başına 1 örnek, 2 epoch ve rastgele başlatılmış modelle yapılan IA³/AdaLoRA resume kontrollerinde kesintisiz ve bölünmüş koşuların epoch geçmişi, adapter, optimizer ve (AdaLoRA'da) allocator durumları birebir eşleşmiştir.
7. Eşleştirilmiş pretrained tam eğitimler ve birden fazla seed deneyleri ayrıca yürütülmelidir.

## 6. Sonuç ve gelecek çalışma

Bu çalışma, EVA-02 görsel temel modeline IA³ ve AdaLoRA adaptörlerini bağlayan ve WHOI verisinde karşılaştırmayı yeniden üretilebilir kılmayı amaçlayan bir pipeline sunar. Nihai yöntem karşılaştırması ancak sabit split'te iki tam eğitim koşusu, dondurulmuş test tahminleri ve paired istatistikler tamamlandıktan sonra yapılabilir. Gelecek adımlar arasında tam WHOI arşivi ve group metadata ile sızıntı kontrollü split, birden fazla seed, sınıf bazlı hata incelemesi ve bağımsız veri kaynağında dış doğrulama bulunur.

## Kaynaklar

- Sosik, H. M. ve Woods Hole Oceanographic Institution. *WHOI-Plankton: Annotated Plankton Images*. https://doi.org/10.1575/1912/7341
- Hugging Face dataset mirror: https://huggingface.co/datasets/nf-whoi/whoi-plankton-small
- Adaptör ve model uygulama ayrıntıları için proje kodu: `src/models.py`, `configs/ia3.yaml`, `configs/adalora.yaml`.
