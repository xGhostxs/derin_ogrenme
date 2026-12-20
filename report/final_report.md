# Bulut Altı Biyo-İndikatör Analizi
## EVA-02 üzerinde IA³ ve AdaLoRA ile fitoplankton sınıflandırması

**Durum:** Deney koşuları tamamlandı. AdaLoRA 20/20 epoch çalıştı; IA³ 17/20
epoch'ta early stopping (patience 4) ile durdu. Bu rapordaki tüm sayılar
`results/logs/`, `results/metrics/` ve `results/predictions/` altındaki gerçek
çıktılardan alınmıştır; tahmini veya doldurulmuş metrik yoktur.

## Özet

Bu çalışma, WHOI-Plankton aynasından seçilen 12 fitoplankton sınıfını
ImageNet-22K üzerinde masked image modeling (MIM) ile ön eğitilmiş EVA-02-Base
görsel temel modeli üzerinde sınıflandırmak ve IA³ ile AdaLoRA
parametre-verimli uyarlama yöntemlerini aynı dondurulmuş split'te
karşılaştırmak üzere kurulmuştur. Veri seti 8.400 train, 1.800 validation ve
1.800 test görüntüsünden oluşur; her sınıfta 700/150/150 görüntü vardır.

Gerçek T4 koşularında IA³ **89.100** (toplam parametrelerin %0,1038'i),
AdaLoRA **2.111.484** (toplamın %2,4027'si) eğitilebilir parametre kullandı.
Test macro-F1 değerleri IA³ için **0,9257**, AdaLoRA için **0,9457**'dir.
AdaLoRA lehine fark **2,01 yüzde puanı** (eşleştirilmiş bootstrap %95 GA
0,98–2,97 pp), McNemar **p = 0,000107**'dir. AdaLoRA 20/20 epoch tamamladı;
IA³ validation macro-F1'i epoch 13'ten sonra iyileşmediği için epoch 17/20'de
early stopping ile durdu. Bu nedenle karşılaştırma eşit epoch bütçeli değildir;
sonuçlar bu sınırlılıkla birlikte okunmalıdır.

## 1. Giriş

Fitoplankton toplulukları sucul ekosistemlerde birincil üretim ve su kalitesiyle
ilişkilidir. Mikroskopi görüntülerinden tür sınıflandırması, manuel incelemeyi
destekleyebilecek bir görsel sınıflandırma problemidir. Benzer görünümlü
plankton sınıfları, küçük morfolojik ayrıntılara dayalı fine-grained ayrım
gerektirir.

Bu projede önceden eğitilmiş EVA-02-Base görsel temsilinin sınırlı sayıda
öğrenilebilir parametreyle uyarlanması incelenmektedir. IA³ aktivasyonları
öğrenilebilir vektörlerle ölçekler. AdaLoRA ise düşük-rank güncelleme bütçesini
eğitim sırasında katmanlar arasında dinamik olarak dağıtır. Amaç, aynı veri
protokolünde yöntemleri performans, eğitilebilir parametre sayısı ve hesaplama
maliyeti yönünden karşılaştırmaktır.

## 2. Veri ve etik/lisans notu

Birincil kaynak WHOI Annotated Plankton Images koleksiyonudur (Sosik ve Woods
Hole Oceanographic Institution, DOI:
[10.1575/1912/7341](https://doi.org/10.1575/1912/7341)); işlenebilir küçük
ayna `nf-whoi/whoi-plankton-small` Hugging Face veri kümesidir. Aynanın lisans
ve erişim şartları rapor tesliminden önce ayrıca teyit edilmelidir; kaynak
deponun lisansı ile aynanın lisansını özdeş kabul etmeyin.

Ön hazırlık betiği dışlama listesindeki genel/karışık etiketleri çıkardıktan
sonra aynadaki en sık görülen 12 sınıfı seçer. Ayna sınıf başına en fazla 1.000
görüntü içerdiğinden seçilen 12 sınıfın her birinde 1.000 görüntü vardır; bu,
daha geniş WHOI popülasyonunun sınıf dağılımını temsil ettiği iddiası değildir.
Betik bozuk örnekleri işaretler, seçili görüntüleri piksel hash'i ile
tekilleştirir ve boyut, kanal modu, gri-ton parlaklık/kontrast istatistiklerini
kaydeder. Yeniden taranan 12.000 görüntünün tümü `L` modundadır; bozuk görüntü,
birebir duplicate ve farklı etiketli exact-hash çakışması sayısı sıfırdır. Seed
42 ile sınıf-stratified bölme 8.400 train, 1.800 validation ve 1.800 test
örneği içeriyor; her sınıfta sırasıyla 700/150/150 görüntü var. Dondurulan split
dosyasının SHA-256 değeri
`501a5c304549ee6b5b3e2e9b81941c45732d093e572beb06a9ec85f11d1ee205`
(LF satır sonları; `.gitattributes` ile sabitlenir). Sonuçlar
`data/manifest.csv`, `data/class_names.json`, `data/splits.csv` dosyalarından
doğrulanabilir.

`data/splits.csv` içindeki `split` alanı bu projenin yeni train/validation/test
bölümünü, `source_split` alanı ise görüntünün HF aynasındaki kaynak bölümünü
gösterir. Yeni test kümesindeki 1.800 satırın tamamı `split=test` olarak
işaretlidir; train/validation/test arasında kaynak indeks veya SHA-256
çakışması yoktur. Tahmin CSV'lerindeki `source_split` sütunu bu nedenle kaynak
provenansıdır, değerlendirme bölümü değildir.

WHOI aynasında cruise/ROI grup metadata'sı bulunmadığından örnek/grup bazlı
bölme garantisi verilemez. Görüntü hash'i aynı görselin birden çok bölüme
girmesini engeller; bunun ötesindeki ilişkili örnek sızıntısı olası bir
sınırlılıktır, gerçekleştiği bu çalışma ile gösterilmemiştir. Farklı etiketle
yinelenen birebir hash'ler olası etiket uyuşmazlığı sinyali olarak sayılır; bu
kontrol görsel uzman incelemesinin yerini tutmaz.

## 3. Yöntem

### 3.1 Ön işleme

Görüntüler gri tona dönüştürülerek üç kanala çoğaltılır ve ImageNet
ortalama/standart sapmasıyla normalize edilir. Tüm görüntüler en-boy oranı
korunarak letterbox ile 224×224'e getirilir: uzun kenar 224 piksele ölçeklenir,
kısa kenar siyah dolgu ile tamamlanır ve hiçbir kenar kırpılmaz. Eğitimde
letterbox sonrası yatay/dikey çevirme, 180 dereceye kadar döndürme ve hafif
parlaklık/kontrast değişimi uygulanır; validation ve test yalnızca letterbox ve
normalizasyon kullanır. Bölme, augmentasyondan önce yapılır. Timm'in EVA-02
model kartındaki varsayılan normalizasyon CLIP ortalama/standart sapmasıdır;
projede ImageNet istatistikleri kullanılmıştır ve tamamlanmış koşular
değiştirilmemiştir. Bu fark Sınırlılıklar bölümünde ayrıca belirtilmiştir.

### 3.2 Model ve uyarlama

**EVA-02-Base mimarisi ve ön eğitimi.** Omurga olarak timm'deki
`eva02_base_patch14_224.mim_in22k` kullanılır. Model ViT-B/14 ailesindendir:
224×224 giriş, 14×14 piksel patch (16×16 = 256 patch token + 1 sınıf token),
768 gizli boyut, 12 transformer bloğu ve 12 dikkat başlığı (başlık boyutu 64)
içerir. Her blokta ayrı `attn.q_proj`, `attn.k_proj`, `attn.v_proj`,
`attn.proj` projeksiyonları; SwiGLU MLP (768→2048→768; `mlp.fc1_g` kapı,
`mlp.fc1_x` değer, `mlp.fc2` çıkış) ve MLP içinde 2048 boyutlu ek bir
LayerNorm bulunur. Konum bilgisi hem RoPE (dönel konum gömme) hem de
öğrenilebilir mutlak konum gömme ile verilir; son temsil `fc_norm`
LayerNorm'undan sonra ortalama havuzlama ile elde edilir. Timm model kartına
göre model 85,8M parametre ve 224×224 girişte 23,2 GMACs'tır.

Model, EVA-02 makalesindeki öz-denetimli masked image modeling (MIM) ön
eğitimiyle ImageNet-22K üzerinde eğitilmiştir. MIM görevinde görüntünün bir
kısmı maskelenir ve öğrenci ağı, maskelenen bölgelerin dil hizalı görsel
özelliklerini EVA-CLIP öğretmeninin ürettiği hedeflere yaklaştırmaya çalışır;
kayıp, öğrenci tahmini ile öğretmen özellikleri arasındaki negatif kosinüs
benzerliğidir. Bu ön eğitim etiket kullanmaz; CLIP öğretmeni sayesinde görsel
temsiller dil ile hizalanmış olur. Projede omurga dondurulur, yalnızca yeni
başlatılan 12 sınıflı `head` (768×12 ağırlık + 12 bias = 9.228 parametre) ve
PEFT adaptörleri eğitilir.

**Adaptasyon hedef modülleri.** Timm modelleri Hugging Face
`PreTrainedModel` olmadığından PEFT `task_type=None` ile sarılır;
`modules_to_save=["head"]` başlığın dondurulmamasını sağlar. Her iki yöntemde
de hedef modüller her blokta yedi lineer katmandır: `attn.q_proj`,
`attn.k_proj`, `attn.v_proj`, `attn.proj`, `mlp.fc1_g`, `mlp.fc1_x`,
`mlp.fc2`; 12 blokta toplam 84 lineer katman adapte edilir. IA³'te
`feedforward_modules=["mlp.fc1_g", "mlp.fc1_x", "mlp.fc2"]` seçilir: bu üç
katmanda ölçek vektörü girişe (sırasıyla 1×768, 1×768, 1×2048), dikkat
projeksiyonlarında ise çıkışa (768×1) uygulanır. Böylece blok başına 6.656,
toplamda 79.872 adaptör parametresi ve 9.228 başlık parametresiyle 89.100
eğitilebilir parametre elde edilir.

AdaLoRA'da aynı 84 katman `init_r=12`, `target_r=8`, `lora_alpha=16`,
`lora_dropout=0.05` ve `deltaT=10` ile düşük-rank güncellemeler alır;
`total_step=5.260` için `tinit=526` (warmup) ve `tfinal=1.052` (son ince ayar)
seçilir. Rank bütçesi `tinit` ile `total_step - tfinal` arasında önem
skorlarına göre katmanlar arasında yeniden dağıtılır ve her başarılı optimizer
adımından sonra artan global step ile güncellenir. Etkin rank toplamı
başlangıçta 1008 (84×12) iken epoch 17'de hedef bütçe olan 672'ye (84×8) iner.
Gerçek WHOI koşularında IA³ için **89.100 / 85.857.048** (%0,1038), AdaLoRA
için **2.111.484 / 87.879.516** (%2,4027) eğitilebilir parametre ölçüldü; bu
değerler G1 smoke testindeki model yapısıyla tutarlıdır ve gerçek eğitim
loglarıyla doğrulanmıştır.

**AdaLoRA neden daha yüksek test macro-F1 elde etti?** Üç etken birlikte
değerlendirilmelidir. Birincisi kapasite farkıdır: AdaLoRA 2.111.484
eğitilebilir parametreyle IA³'ün 89.100 parametresinin yaklaşık 23,7 katını
kullanır; IA³ yalnızca kanal bazlı çarpımsal ölçekleme yaparken AdaLoRA her
katmanda düşük-rank A/B matrisleri ve E ölçekleme vektörüyle daha ifade gücü
yüksek bir ağırlık güncellemesi öğrenir. İkincisi, AdaLoRA'nın önem tabanlı
rank dağıtıcısı 84 katman arasında bütçeyi dinamik olarak yeniden
paylaştırarak göreve duyarlı katmanlara daha fazla rank ayırır. Üçüncüsü
bütçe ve optimizasyon farkıdır: AdaLoRA 20/20 epoch ve 5.258 optimizer adımı
tamamlarken IA³ 17/20 epoch ve 4.470 adımda erken durmuştur. Bu nedenle fark
tek başına "AdaLoRA yöntemi daha iyi" şeklinde nedensel yorumlanamaz;
parametre, epoch/adım ve öğrenme oranı (IA³ 1e-3, AdaLoRA 5e-4) bütçeleri eşit
değildir.

### 3.3 Eğitim ve adil karşılaştırma

Her yöntem aynı seed (42), split ve preprocessing protokolünü kullanır; cuDNN
deterministik ve benchmark kapalıdır. Hiperparametreler `configs/ia3.yaml` ve
`configs/adalora.yaml` içindedir. Optimizer AdamW; scheduler cosine decay ve %5
warmup; kayıp label smoothing=0.1 olan cross-entropy'dir. Seçilen eğitim
kümesinde sınıfların her birinde 700 örnek vardır; bu dengeli alt kümede sınıf
ağırlığı veya `WeightedRandomSampler` kullanılmaz, epoch örnekleri
`shuffle=True` ile karıştırılır. Best checkpoint validation macro-F1 ile
seçilir. AMP overflow nedeniyle atlanan optimizer adımında scheduler ve
AdaLoRA allocator ilerletilmez; atlanan adım sayısı kaydedilir.

Koşu ayarları:

| Ayar | IA³ | AdaLoRA |
| :--- | ---: | ---: |
| Epoch (planlanan) | 20 | 20 |
| Batch size | 32 | 16 |
| Gradient accumulation | 1 | 2 |
| Optimizer adımı / epoch | 263 | 263 |
| Toplam optimizer adımı | 5.260 | 5.260 |
| Öğrenme oranı | 1e-3 | 5e-4 |
| Early stopping patience | 4 | 4 (rank bütçesi korunarak) |

Her koşu config, split ve kaynak kod SHA-256 değerleri, Git commit ve dirty
durumu, epoch logları, resume boyunca biriktirilen eğitim süresi/peak CUDA VRAM,
test tahmini ve checkpoint kaydeder. Kısa `--max-per-class` denemeleri yalnızca
pipeline doğrulamasıdır ve nihai test sonucu olarak sunulmamıştır.

### 3.4 Metrikler ve açıklanabilirlik

Birincil ölçüt macro-F1'dir. Accuracy, balanced accuracy, Cohen's kappa ve sınıf
bazlı precision/recall/F1 da raporlanır. Aynı test örneklerindeki iki model
tahminine McNemar testi uygulanır; macro-F1 farkı için eşleştirilmiş bootstrap
%95 güven aralığı hesaplanır (1.000 bootstrap, seed 42). Son ViT bloğundaki
`norm1` katmanı Grad-CAM hedefi olarak kullanılır. Grad-CAM görsel yerelleştirme
ipucudur; nedensellik kanıtı değildir.

## 4. Deneysel sonuçlar

### 4.1 Koşu özeti

| Yöntem | Epoch | Eğitilebilir parametre | Parametre % | Süre | Peak VRAM | En iyi val macro-F1 | En iyi epoch |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| IA³ | 17/20 (early stop) | 89.100 | 0,1038 | 2.982,3 s (49 dk 42 s) | 5,365 GiB | 0,9288 | 13 |
| AdaLoRA | 20/20 | 2.111.484 | 2,4027 | 5.304,4 s (88 dk 24 s) | 3,108 GiB | 0,9493 | 16 |

IA³'ün validation macro-F1 eğrisi epoch 11–13 civarında platoya ulaştı; en iyi
değer epoch 13'te 0,92883 oldu ve sonraki dört epoch'ta iyileşme görülmedi.
Patience 4 dolduğunda koşu epoch 17/20'de durduruldu. AdaLoRA 20 epoch'un
tamamını çalıştırdı; en iyi validation macro-F1 epoch 16'da 0,94930 oldu.

### 4.2 Test metrikleri

Test kümesi 1.800 görüntüdür (12 sınıf × 150). Değerlendirme, validation
macro-F1'ine göre seçilen en iyi checkpoint ile yapılmıştır.

| Yöntem | Accuracy | Macro-F1 | Weighted F1 | Balanced accuracy | Cohen's kappa | Test N |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| IA³ | 0,9267 | **0,9257** | 0,9257 | 0,9267 | 0,9200 | 1.800 |
| AdaLoRA | 0,9461 | **0,9457** | 0,9457 | 0,9461 | 0,9412 | 1.800 |

AdaLoRA, IA³'e göre test macro-F1'de **+0,0201** (2,01 yüzde puanı) daha
yüksektir. Buna karşılık AdaLoRA'nın eğitilebilir parametre sayısı IA³'ün
yaklaşık **23,7 katıdır** (2.111.484 / 89.100). Eğitim süresi de yaklaşık
1,78 kat daha uzundur (5.304 s / 2.982 s). IA³ daha düşük parametre ve süre
maliyetiyle 0,9257 macro-F1'e ulaşmıştır.

### 4.3 İstatistiksel karşılaştırma

Aynı 1.800 test örneği üzerinde eşleştirilmiş McNemar tablosu:

|  | AdaLoRA doğru | AdaLoRA yanlış |
| :--- | ---: | ---: |
| **IA³ doğru** | 1.647 | 21 |
| **IA³ yanlış** | 56 | 76 |

- McNemar istatistiği: **15,013**; p = **0,000107**.
- AdaLoRA − IA³ macro-F1 farkı: **0,020052**.
- Eşleştirilmiş bootstrap %95 GA: **[0,009751, 0,029749]** (yaklaşık 0,98–2,97
  yüzde puanı).
- GA sıfırı içermediğinden ve McNemar p < 0,05 olduğundan, bu test kümesinde
  AdaLoRA lehine fark istatistiksel olarak anlamlıdır. Bu, tek seed'li tek
  split'lik bir karşılaştırmadır; popülasyon düzeyinde genelleme iddiası
  değildir.

### 4.4 Sınıf bazlı analiz ve hata desenleri

Her iki model de `Thalassionema` (IA³ F1 0,9900; AdaLoRA 0,9967) ve
`Chaetoceros_didymus_flagellate` (0,9833; 0,9832) sınıflarında çok yüksek
performans gösterdi. En zayıf sınıf her iki modelde de `Leptocylindrus` oldu
(IA³ 0,8100; AdaLoRA 0,8702). IA³'te `dino30` 0,8772 ve `Rhizosolenia` 0,8784
ile izlerken, AdaLoRA'da bu sınıflar 0,9003 ve 0,9369'a yükseldi.

Test karmaşıklık matrislerinden en sık karışmalar:

| Gerçek → Tahmin | IA³ | AdaLoRA |
| :--- | ---: | ---: |
| dino30 → Thalassiosira | 16 | 15 |
| Leptocylindrus → Rhizosolenia | 14 | 8 |
| Rhizosolenia → Leptocylindrus | 10 | 5 |
| Thalassiosira → dino30 | 9 | 7 |
| dino30 → Prorocentrum | 9 | 3 |
| Leptocylindrus → Cerataulina | 8 | 10 |
| Leptocylindrus → Guinardia_delicatula | 7 | 7 |

Hata deseni, özellikle `Leptocylindrus`, `Rhizosolenia`, `Cerataulina` ve
`Guinardia_delicatula` arasındaki ince morfolojik ayrımlarda yoğunlaşıyor.
`dino30` ile `Thalassiosira` çifti de her iki modelde en büyük tek karışma
kaynağıdır. Sınıf bazlı tam tablolar
`results/tables/classification_report_ia3.csv`,
`results/tables/classification_report_adalora.csv` ve hata listeleri
`results/tables/error_analysis_*.csv` dosyalarındadır.

Yanlış sınıflandırılan örneklerin galerisi `results/figures/error_gallery_ia3.png`
ve `results/figures/error_gallery_adalora.png` dosyalarındadır. Test hataları en
çok `dino30 → Thalassiosira` karışmasında (IA³ 16, AdaLoRA 15) ve
`Leptocylindrus`'un `Rhizosolenia`, `Cerataulina` ve `Guinardia_delicatula` ile
karıştırılmasında yoğunlaşmaktadır. Galeri temsilî örnekler içerir; tam liste
`results/tables/error_analysis_*.csv` dosyasındadır.

### 4.5 Eğitim eğrileri ve Grad-CAM

Eğitim/validation kayıp ve validation macro-F1 eğrileri
`results/figures/curves_ia3.png` ve `results/figures/curves_adalora.png`
dosyalarındadır. IA³'te train loss düşmeye devam ederken validation macro-F1
epoch 13'ten sonra sabit kaldı; bu, early stopping kararının temelidir.
AdaLoRA'da validation macro-F1 epoch 16'da 0,9493 ile zirve yaptı ve son
epoch'larda 0,9488 civarında stabilize oldu.

Grad-CAM galerileri `results/figures/gradcam_ia3.png` ve
`results/figures/gradcam_adalora.png`; hedef katman son ViT bloğunun `norm1`
çıktısıdır. Görseller, modellerin doğru ve yanlış örneklerde ağırlıklı olarak
hücre gövdesine baktığını göstermektedir; ancak bu, modelin biyolojik olarak
doğru gerekçeyle karar verdiğinin kanıtı değildir.

AdaLoRA rank bütçesi `1008`den başlayıp epoch 17'de `672`ye indi; epoch 4 ve
11'deki geçici düşüşler allocator mask güncellemelerinin ara durumlarıdır
(`results/figures/adalora_rank_budget.png`). Grad-CAM yardımcıları `src/xai.py`
modülünde yer almaktadır.

### 4.6 Early stopping ve bütçe notu

IA³ koşusu 17/20 epoch'ta tamamlanmıştır; `early_stopped=true`,
`optimizer_schedule_complete=false`, `global_step=4.470/5.260`. Test metrikleri
en iyi validation checkpoint'inden (epoch 13) hesaplanmıştır. IA³'te de 1
optimizer adımı AMP overflow nedeniyle atlanmıştır: 17 epoch × 263 adım =
4.471 beklenirken `global_step=4.470` ve `skipped_optimizer_steps=1`'dir.
AdaLoRA koşusu 20/20 epoch'u tamamlamıştır; logdaki `early_stopped=true`
bayrağı, patience eşiğinin son epoch'ta dolmasından kaynaklanır, epoch sayısını
kısaltmamıştır. AdaLoRA'da AMP overflow nedeniyle 2 optimizer adımı
atlanmıştır; bu nedenle `global_step=5.258/5.260` ve
`skipped_optimizer_steps=2`'dir.

Bu nedenle iki yöntem arasındaki karşılaştırma **eşit epoch bütçeli değildir**.
IA³'ün erken durması, 20 epoch zorlanması durumunda test sonucunun ne olacağını
belirsiz bırakır. Yine de raporlanan test metrikleri, donmuş test kümesinde ve
seçilmiş checkpoint'ler üzerinde gerçek ölçümlerdir; hiçbir değer tahmin
edilmemiştir.

## 5. Sınırlılıklar

1. Küçük HF mirror, orijinal WHOI arşivinin tamamını temsil etmeyebilir.
2. Mirror lisansı/erişim koşulları ve aynanın veri dönüşümleri doğrulanmalıdır.
3. Grup/cruise metadata'sı yoktur; hash deduplication tüm ilişkili örnek
   sızıntısını dışlamaz.
4. 12 sınıfa ve tek seed'e dayalı karşılaştırma tüm plankton topluluklarına
   genellenemez.
5. IA³ 17/20'de early stopping ile durmuştur; AdaLoRA 20/20 çalışmıştır. Epoch
   bütçeleri eşit değildir.
6. Eğitilebilir parametre bütçeleri eşit değildir (89.100'e karşı 2.111.484).
   Bu nedenle sonuç, "eşit parametre bütçesinde hangi yöntem daha iyi?" sorusuna
   doğrudan cevap vermez.
7. Grad-CAM açıklamaları nedensel değildir ve modelin gerçek biyolojik
   gerekçesini tek başına kanıtlamaz.
8. Yeni split, HF aynasındaki kaynak bölümleri korumaz; 12 sınıflı havuzdan
   yeniden stratifiye edilmiştir. Kaynak `source_split` yalnızca provenans
   olarak raporlanmıştır.
9. Dış doğrulama, çoklu seed ve bağımsız veri kaynağı deneyleri yapılmamıştır.
10. G1 smoke testleri ve CPU resume doğrulamaları altyapı kontrolleridir;
    pretrained tam eğitim sonucu değildir. Sınıf başına 1 örnek, 2 epoch ve
    rastgele başlatılmış modelle yapılan IA³/AdaLoRA resume kontrollerinde
    kesintisiz ve bölünmüş koşuların epoch geçmişi, adapter, optimizer ve
    (AdaLoRA'da) allocator durumları birebir eşleşmiştir.
11. EVA-02'nin timm model kartındaki varsayılan normalizasyonu CLIP ortalama
    ve standart sapmasıdır; bu projede `src/data.py` ImageNet ortalama ve
    standart sapmasını kullanmıştır. Tamamlanmış koşular bu farkla
    yürütülmüştür ve yeniden eğitim yapılmamıştır; bu uyumsuzluk sonuçları
    etkilemiş olabilir ve ileride CLIP normalizasyonuyla karşılaştırma
    yapılmalıdır.
12. Öğrenme oranları (IA³ 1e-3, AdaLoRA 5e-4) ve tamamlanan optimizer adımı
    sayıları (4.470 ve 5.258) eşit değildir; bu nedenle karşılaştırma eşit
    ayarlanmış bir hiperparametre bütçesi deneyi değildir.

## 6. Sonuç ve gelecek çalışma

Aynı dondurulmuş split'te AdaLoRA, IA³'e göre test macro-F1'de 2,01 yüzde
puanı daha yüksek performans göstermiştir (0,9457'ye karşı 0,9257; McNemar
p=0,000107). Bu fark, AdaLoRA'nın yaklaşık 23,7 kat daha fazla eğitilebilir
parametresi, 84 katmanda dinamik rank dağıtımı ve 20/20 epoch tamamlamasıyla
birlikte okunmalıdır; IA³ ise çok daha küçük parametre bütçesiyle 0,9257
macro-F1'e ulaşarak güçlü bir parametre-verimliliği alternatifi olduğunu
göstermiştir. AdaLoRA'nın kazancı yaklaşık 1,78 kat daha uzun eğitim süresi ve
eşit olmayan epoch/parametre bütçeleriyle elde edilmiştir.

Gelecek çalışmalar için öneriler: (i) IA³'yü 20 epoch'a tamamlayıp eşit epoch
bütçesinde karşılaştırmak, (ii) AdaLoRA'nın parametre bütçesini IA³'e yakın
seçerek eşit bütçeli bir karşılaştırma yapmak, (iii) en az üç seed ile
sonuçların kararlılığını ölçmek, (iv) tam WHOI arşivi ve grup metadata'sı ile
sızıntı kontrollü split kurmak, (v) bağımsız bir veri kaynağında dış
doğrulama yapmak ve (vi) EVA-02'nin varsayılan CLIP normalizasyonuyla
ImageNet normalizasyonunu karşılaştırmaktır.

## Kaynaklar

- Sosik, H. M. ve Woods Hole Oceanographic Institution. *WHOI-Plankton:
  Annotated Plankton Images*. https://doi.org/10.1575/1912/7341
- Hugging Face dataset mirror:
  https://huggingface.co/datasets/nf-whoi/whoi-plankton-small
- Fang, Y., Sun, Q., Wang, X., Huang, T., Wang, X. ve Cao, Y. (2023).
  *EVA-02: A Visual Representation for Neon Genesis*. arXiv:2303.11331;
  *Image and Vision Computing*, 149, 105171 (2024).
  https://doi.org/10.1016/j.imavis.2024.105171
- Sun, Q., Fang, Y., Wu, L., Wang, X. ve Cao, Y. (2023). *EVA-CLIP:
  Improved Training Techniques for CLIP at Scale*. arXiv:2303.15389
- Liu, H., Tam, D., Muqeeth, M., Mohta, J., Huang, T., Bansal, M. ve
  Raffel, C. (2022). *Few-Shot Parameter-Efficient Fine-Tuning is Better and
  Cheaper than In-Context Learning*. NeurIPS 2022. arXiv:2205.05638
- Zhang, Q., Chen, M., Bukharin, A., Karampatziakis, N., He, P., Cheng, Y.,
  Chen, W. ve Zhao, T. (2023). *AdaLoRA: Adaptive Budget Allocation for
  Parameter-Efficient Fine-Tuning*. ICLR 2023. arXiv:2303.10512
- timm model kartı:
  https://huggingface.co/timm/eva02_base_patch14_224.mim_in22k
- Efron, B. ve Tibshirani, R. J. (1993). *An Introduction to the
  Bootstrap*. Chapman & Hall/CRC.
- Dietterich, T. G. (1998). *Approximate Statistical Tests for Comparing
  Supervised Classification Learning Algorithms*. Neural Computation,
  10(7), 1895–1923.
- McNemar, Q. (1947). *Note on the sampling error of the difference between
  correlated proportions or percentages*. Psychometrika, 12(2), 153–157.
- Adaptör ve model uygulama ayrıntıları için proje kodu: `src/models.py`,
  `configs/ia3.yaml`, `configs/adalora.yaml`.

## Ek: Yeniden üretilebilirlik

- Koşu commit'i: `ff16d252b1780dd72fe8306ad4db82edb5b0b87d`; `git_dirty=false`.
- Her iki koşuda da `source_mismatch_allowed=true` (4 epoch'luk checkpoint'ten
  devam edilirken kod sürümü değiştiği için).
- Loglar: `results/logs/ia3_whoi.{json,csv}`,
  `results/logs/adalora_whoi.{json,csv}`.
- Test metrikleri: `results/metrics/ia3_test.json`,
  `results/metrics/adalora_test.json`.
- Test tahminleri: `results/predictions/test_ia3.csv`,
  `results/predictions/test_adalora.csv` (her biri 1.800 satır).
- İstatistik: `results/metrics/statistical_tests.json`,
  `results/tables/statistical_tests.csv`.
- Özet tablo: `results/tables/final_results.{csv,md}`.
- Yeniden üretim komutları:

```powershell
python scripts\prepare_whoi_data.py
python scripts\train.py --method ia3 --output-dir results
python scripts\train.py --method adalora --output-dir results
python scripts\evaluate.py
python scripts\generate_gradcam.py --method ia3
python scripts\generate_gradcam.py --method adalora
python scripts\collect_results.py
```

- Checkpoint'ler (`results/checkpoints/`) boyut nedeniyle Git dışında tutulur;
  log, metrik, tahmin, tablo ve figürler repoda izlenir.
- Yeni figürler ve meta veriler:
  `results/figures/adalora_rank_budget.{png,json}`,
  `results/figures/error_gallery_*.{png,json}`.
- Nihai sonuçların çıktıları gömülü notebook'u:
  `notebooks/final_results.ipynb` (mevcut `results/` dosyalarından üretilir;
  yeniden eğitim gerektirmez).
- İlgili betik ve modüller: `src/xai.py`, `scripts/plot_adalora_rank.py`,
  `scripts/generate_error_gallery.py`.
