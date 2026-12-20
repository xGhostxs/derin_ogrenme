# Sunum Çalışma Notları — Soru & Cevap

**Proje:** Bulut Altı Biyo-İndikatör Analizi — EVA-02 üzerinde IA³ ve AdaLoRA ile fitoplankton sınıflandırması  
**Ekip:** Eyüp Cankat Sümer · Buse Gündüz · Salih Emre Kesici · Yusuf Karaman  
**Amaç:** 10 dakikalık sunum sonrası hocanın sorabileceği sorulara kısa, doğru ve tutarlı cevaplar hazırlamak. Tüm sayılar gerçek `results/` çıktılarından alınmıştır; tahmin veya uydurma değer yoktur.

---

## 0. 30 saniyelik proje özeti

WHOI-Plankton aynasından seçilen 12 fitoplankton sınıfında, ImageNet-22K üzerinde masked image modeling (MIM) ile ön eğitilmiş EVA-02-Base omurgasını dondurup yalnızca küçük PEFT adaptörlerini eğittik. Aynı dondurulmuş split'te IA³ ve AdaLoRA'yı karşılaştırdık. IA³ %0,1038 eğitilebilir parametreyle test macro-F1 **0,9257**; AdaLoRA %2,4027 parametreyle **0,9457** elde etti. Fark **+0,0201** (2,01 pp), bootstrap %95 GA **[0,0098; 0,0297]**, McNemar **p = 0,000107**. Ancak parametre, epoch/adım ve öğrenme oranı bütçeleri eşit değil; bunu sınırlılık olarak açıkça raporluyoruz.

---

## 1. Hızlı referans — ezberlenecek sayılar

| Başlık | Değer |
| :--- | :--- |
| Veri seti | WHOI-Plankton, HF aynası `nf-whoi/whoi-plankton-small` |
| Sınıf sayısı | 12 |
| Toplam görüntü | 12.000 (12 × 1.000) |
| Split | 8.400 train / 1.800 validation / 1.800 test |
| Sınıf başına | 700 / 150 / 150 |
| Split seed | 42; `data/splits.csv` (LF normalize edilmiş içerik) SHA-256 `501a5c30…1ee205` |
| Omurga | `eva02_base_patch14_224.mim_in22k` (ViT-B/14) |
| Giriş | 224 × 224; 14 × 14 patch → 256 patch + 1 cls |
| Derinlik / boyut / head | 12 blok / 768 / 12 head (head dim 64) |
| MLP | SwiGLU 768 → 2048 → 768; MLP içi LayerNorm(2048) |
| Konum | RoPE + öğrenilebilir mutlak konum gömme |
| Son temsil | Ortalama havuzlama (cls hariç) + `fc_norm` LayerNorm |
| Timm model kartı | 85,8M parametre; 224×224'te 23,2 GMACs |
| IA³ eğitilebilir | **89.100 / 85.857.048** (%0,1038) |
| AdaLoRA eğitilebilir | **2.111.484 / 87.879.516** (%2,4027) |
| IA³ adaptör / head | 79.872 + 9.228 = 89.100 |
| AdaLoRA / IA³ parametre oranı | **23,7×** |
| Hedef modül | 7 modül/blok × 12 = **84 lineer katman** |
| IA³ test macro-F1 | **0,9257** |
| AdaLoRA test macro-F1 | **0,9457** |
| Fark | **+0,0201** (2,01 pp) |
| Bootstrap %95 GA | **[0,0098; 0,0297]** (1.000 örnek, seed 42) |
| McNemar | **15,013**; p = **0,000107** |
| IA³ epoch | 17/20 (early stop); en iyi val 0,9288 (epoch 13) |
| AdaLoRA epoch | 20/20; en iyi val 0,9493 (epoch 16) |
| IA³ süre / VRAM | 2.982,3 s (49 dk 42 s) / 5,365 GiB |
| AdaLoRA süre / VRAM | 5.304,4 s (88 dk 24 s) / 3,108 GiB |
| Süre oranı | **1,78×** |
| IA³ global step | 4.470 / 5.260 (1 atlanan) |
| AdaLoRA global step | 5.258 / 5.260 (2 atlanan) |
| AdaLoRA rank | 1008 → 672; hedefe epoch 17'de ulaşıldı |
| En zayıf sınıf | Leptocylindrus: IA³ 0,8100 / AdaLoRA 0,8702 |
| En sık karışma | dino30 → Thalassiosira: 16 / 15 |
| Ortak karışma | Leptocylindrus → Rhizosolenia: 14 / 8 |

---

## 2. Slayt bazlı savunma — her slaydın ana mesajı

| Slayt | Ana mesaj | İlk soru |
| :--- | :--- | :--- |
| 1 — Kapak | 12 sınıflı fitoplankton sınıflandırmasında IA³ vs AdaLoRA | “Neden bu konu?” |
| 2 — Motivasyon | Fitoplankton ekosistem/alg izleme için önemli; uzman incelemesini destekler | “Neden 12 sınıf?” |
| 3 — Veri | 12.000 görüntü, dengeli stratified split, duplicate temizliği | “Veri sızıntısı var mı?” |
| 4 — Protokol | Online veri augmentasyonu (gradient augmentation değil), validation, batch/grad accumulation (32×1 vs 16×2) | “Gradient augmentation nedir?” |
| 5 — EVA-02 | MIM + EVA-CLIP öğretmenli ViT-B/14 omurga; 257 token, 768 boyut, 12 blok; dondurulmuş gövde + adaptör + head | “768 boyut ne demek?” |
| 6 — IA³ | FF girişe, dikkat çıkışa ölçek vektörleri; 79.872 adaptör + 9.228 head = 89.100 (%0,1038), 0,9257 | “IA³ tam olarak neyi ölçekliyor?” |
| 7 — AdaLoRA | W=W₀+PΛQ; önem skoru + diklik düzenleyicisi; 1008→672 rank; %2,4027, 0,9457; katman bazlı rank logu yok | “Rank katman bazında nasıl değişti?” |
| 8 — Sonuçlar | +2,01 pp; 23,7× parametre, 1,78× süre; paired bootstrap GA [0,0098; 0,0297]; McNemar p=0,000107; sınıf bazlı F1 | “Bootstrap neden?” |
| 9 — Hata analizi | Konfüzyon matrisleri (132 vs 97 hata), en sık 7 karışma, en zayıf Leptocylindrus, iyileştirme önerileri | “En çok nerede karışıyor?” |
| 10 — Kapanış | Küçük bütçe güçlü alternatif; sınırlılıklar ve gelecek iş | “En büyük sınırlılık ne?” |

---

## 3. Kavramsal sorular ve cevaplar

### A. Problem, veri ve etik

**S1. Projeyi tek cümleyle nasıl özetlersiniz?**  
WHOI-Plankton'un 12 sınıflı dengeli alt kümesinde, dondurulmuş EVA-02-Base omurgası üzerinde IA³ ve AdaLoRA parametre-verimli uyarlama yöntemlerini aynı split'te karşılaştırdık; AdaLoRA test macro-F1'de 2,01 pp önde, ancak 23,7× daha fazla eğitilebilir parametre ve 1,78× daha uzun eğitimle.

**S2. Neden fitoplankton?**  
Fitoplankton ekosistem sağlığı ve su kalitesi izlemede biyo-indikatör; mikroskop altında tür ayrımı uzmanlık ve zaman gerektiriyor. Görsel sınıflandırma, uzman incelemesini destekleyen bir araştırma prototipi olarak değerli. Tıbbi/ekolojik karar sisteminin yerine geçtiğini iddia etmiyoruz.

**S3. Veri seti nereden geldi?**  
Orijinal WHOI-Plankton koleksiyonu (DOI `10.1575/1912/7341`); işlenebilir ayna Hugging Face'te `nf-whoi/whoi-plankton-small`. Eğitim/değerlendirme bu aynadan üretilen `data/splits.csv` ile yapıldı.

**S4. Neden 12 sınıf?**  
Aynadaki en sık görülen ve hedef dışı/genel etiketlerden arındırılmış 12 sınıfı seçtik. Her sınıfta 1.000 görüntü var; bu dengeli alt küme, sınıf dengesizliği etkisini azaltıp karşılaştırmayı sadeleştiriyor. Daha fazla sınıf daha zor ve daha pahalı olurdu.

**S5. Neden yalnızca 12.000 görüntü?**  
12 sınıf × 1.000 = 12.000 görüntü. Dengeli alt küme, T4 üzerinde 20 epoch'luk iki koşu ve tek seed'lik kontrollü karşılaştırma için yeterli ve yönetilebilir. Daha büyük veri, güçlü parametre-verimliliği adaptörlerinin avantajını daha net ölçmek için gelecek iş; Tam WHOI arşivi bu projenin hesaplama bütçesinin dışında.

**S6. Split nasıl yapıldı?**  
Sınıf bazında stratified %70 / %15 / %15: 700 train, 150 validation, 150 test. Seed 42; split dosyası hash ile donduruldu (`501a5c30…1ee205`, LF normalize edilmiş içerik; Windows CRLF checkout'unda ham bayt hash'i değişir). Train/validation/test arasında hash çakışması yok.

**S7. Veri sızıntısı var mı?**  
Birebir aynı görüntüler SHA-256 ile tekilleştirildi ve split öncesi çıkarıldı; seçili 12.000 görüntüde duplicate/bozuk örnek bulunmadı. Ancak aynı cruise/örnek grubuna ait ilişkili görüntüler farklı split'lere düşmüş olabilir; aynada grup metadata'sı yok. Bunu sınırlılık olarak açıkça yazdık.

**S8. Neden group split yapmadınız?**  
Ayna cruise/ROI/örnek grubu metadata'sı sunmuyor. Yalnızca görüntü hash'i ile birebir kopyaları ayırabildik; ilişkili görüntülerin grup bazlı ayrılması garanti değil. Gelecek çalışmada tam WHOI metadata'sıyla grup-bazlı split öneriyoruz.

**S9. Etik/lisans durumu ne?**  
Orijinal WHOI arşivine atıf veriyoruz; aynanın lisans/erişim koşulları belirsiz olduğu için teslimden önce teyit edilmesi gerektiğini raporluyoruz. Kişisel veri yok; araştırma amaçlı, ticari olmayan bir prototip. Görüntüleri yeniden dağıtmıyoruz; kod ve sonuçları paylaşıyoruz.

**S10. Görüntüler gri; neden 3 kanal?**  
EVA-02 ImageNet/CLIP ön eğitiminde RGB giriş görüyor. Gri tonu üç kanala çoğaltmak, ön eğitilmiş filtrelerle uyumu koruyor; tek kanal için modelin ilk konvolüsyonunu değiştirmek gerekirdi.

**S11. Neden letterbox, neden resize/crop değil?**  
Letterbox uzun kenarı 224'e ölçekleyip kısa kenarı siyah dolguyla tamamlıyor; en-boy oranı korunuyor ve hiçbir kenar kırpılmıyor. İnce filamentli fitoplanktonlarda crop, ayırt edici morfolojiyi kesebilir; letterbox tüm hücreyi korur.

**S12. Normalizasyon neden ImageNet?**  
`src/data.py` ImageNet ortalama/standart sapması kullanıyor; timm'in EVA-02 model kartındaki varsayılanı CLIP normalizasyonu. Bu bir uyumsuzluk ve sınırlılık. İki yöntem de aynı ön işlemeyi kullandığı için iç karşılaştırma geçerli; mutlak performans optimal olmayabilir. Tamamlanmış koşuları yeniden eğitmedik; gelecek çalışmada CLIP normalizasyonuyla karşılaştırma öneriyoruz.

**S13. Augmentasyon ne kullandınız? “Gradient augmentation” nedir?**  
Ayrı bir “gradient augmentation” işlemi yok; kastedilen eğitim girdilerine **online veri augmentasyonu**: letterbox sonrası yatay/dikey çevirme (p=0,5), 180°'ye kadar döndürme, parlaklık/kontrast jitter (±0,15). Validation/test yalnızca letterbox + normalizasyon; augmentasyon split'ten sonra yalnızca train'e uygulanıyor. Gradyanlara ek bir müdahale (gradient noise/clip dışında) yapılmıyor.

**S14. Neden 180° döndürme?**  
Mikroskop altında planktonun doğal bir “yukarı” yönü yok; döndürme, konum değişmezliği kazandırıyor ve sınırlı veride çeşitlilik sağlıyor. Çevirme de benzer şekilde morfolojiyi bozmadan varyasyon üretiyor.

**S15. Sınıf dengesi nasıl ele alındı?**  
Her sınıfta 700 train görüntüsü var; sampler veya sınıf ağırlığı kullanmadık, epoch içinde `shuffle=True`. Testte her sınıftan 150 görüntü olduğu için accuracy ve balanced accuracy yakın; yine de ana metrik macro-F1.

**S16. `source_split` ile `split` farkı ne?**  
`source_split`, görüntünün Hugging Face aynasındaki orijinal split adı (train/validation/test); `split` ise bizim dondurulmuş 70/15/15 bölmemiz. Tahminler ve hata galerisi yalnızca bizim `split=test` satırlarını kullanır; `source_split`'in train görünmesi sızıntı değildir.

**S17. Neden 700/150/150?**  
Sınıf başına 1.000 görüntünün %70/%15/%15'i. Bu, 8.400 train / 1.800 validation / 1.800 test veriyor; test kümesi McNemar ve bootstrap için yeterli büyüklükte, sınıf başına 150 örnekle dengeli.

### B. Model ve EVA-02

**S18. Neden EVA-02-Base seçtiniz?**  
EVA-02, MIM ile ön eğitilmiş güçlü bir ViT omurgası; ince taneli görsel ayrım için zengin özellikler sunuyor. Base/14 varyantı 85,8M parametre ve 23,2 GMACs ile T4'e sığıyor, timm'de doğrudan destekleniyor. Daha büyük EVA-02 varyantları hesaplama bütçemizi aşıyordu.

**S19. EVA-02 tam olarak nedir?**  
ViT-B/14 tabanlı, 224×224 girişli, 12 transformer bloğu ve 768 gizli boyutlu bir görsel temel model. ImageNet-22K üzerinde masked image modeling ile ön eğitilmiş; EVA-CLIP öğretmeniyle dil hizalı görsel temsiller öğreniyor. Biz yalnızca omurgayı kullanıp 12 sınıflı head ekledik.

**S20. MIM (masked image modeling) nedir?**  
Görüntünün bir kısmı maskelenir; öğrenci ağı maskelenen bölgeler için öğretmenin ürettiği görsel özellikleri tahmin etmeye çalışır. Etiket kullanılmaz; öz-denetimli bir ön eğitim görevidir. Bu sayede model, sınıflandırma etiketleri olmadan güçlü görsel temsiller öğrenir.

**S21. EVA-CLIP öğretmeni ne yapıyor?**  
EVA-CLIP, görsel ve metin temsillerini kontrastif olarak hizalayan bir model. MIM sırasında öğretmen, maskelenen bölgelerin “hedef” görsel özelliklerini üretiyor; öğrenci bu hedeflere yaklaşıyor. Böylece öğrenci yalnızca piksel değil, dil ile hizalanmış anlamsal özellikler öğreniyor.

**S22. Kayıp neden negatif kosinüs benzerliği?**  
Öğrenci ve öğretmen özellikleri arasındaki kosinüs benzerliğini maksimize etmek, negatif kosinüs kaybını minimize etmek demek. Kosinüs, özellik vektörünün ölçeğinden bağımsız yön benzerliği ölçtüğü için MIM/self-distillation'da yaygın ve kararlı bir seçim.

**S23. Mimariyi biraz açar mısınız?**  
224×224 giriş, 14×14 patch → 16×16 = 256 patch token + 1 sınıf token (257). 12 blok, 768 gizli boyut, 12 dikkat başlığı (başlık boyutu 64). Her blokta ayrı `attn.q_proj/k_proj/v_proj/proj` ve SwiGLU MLP (`mlp.fc1_g` kapı, `mlp.fc1_x` değer, `mlp.fc2` çıkış; 768→2048→768), MLP içinde 2048 boyutlu ek LayerNorm. Konum bilgisi RoPE + öğrenilebilir mutlak konum gömme; son temsil için cls hariç patch token'ları ortalama havuzlanır, ardından `fc_norm` LayerNorm uygulanır.

**S24. 85,8M parametre ve 23,2 GMACs ne anlama geliyor?**  
85,8M, modelin yaklaşık parametre büyüklüğü; 23,2 GMACs, 224×224 girişte bir ileri geçişin yaklaşık çarpma-toplama işlem yükü. İkisi de timm model kartından; eğitim maliyeti ve T4 uygunluğu için önemli.

**S25. SwiGLU nedir, neden kullanılıyor?**  
SwiGLU, kapılı bir MLP varyantı: bir doğrusal katman SiLU aktivasyonuyla kapı, diğeri değer üretir; çarpılıp çıkış katmanına verilir. EVA-02 mimarisinin parçası; standart GELU MLP'ye göre daha iyi optimizasyon/ifade gücü sağladığı raporlanıyor. Biz mimariyi değiştirmedik, olduğu gibi kullandık.

**S26. Hem RoPE hem mutlak konum gömme neden var?**  
EVA-02'nin tasarımı böyle; RoPE dönel konum bilgisini dikkat içinde verirken öğrenilebilir mutlak konum gömme de ek bilgi sağlıyor. Biz ön eğitilmiş ağırlıkları kullandığımız için bu tasarımı koruduk.

**S27. `fc_norm` ve ortalama havuzlama ne yapıyor?**  
Son bloktan çıkan cls-dışı patch token'ları önce ortalama havuzlanır, ardından `fc_norm` LayerNorm'undan geçirilir; sınıflandırma head'i bu global temsili kullanıyor. EVA-02'nin varsayılan havuzlama biçimi; CLS token'ı doğrudan kullanmak yerine ortalama havuzlama tercih edilmiş.

**S28. Neden omurgayı dondurdunuz?**  
PEFT'in amacı bu: ön eğitilmiş güçlü temsilleri koruyup yalnızca küçük adaptörleri eğitmek. Dondurma, catastrophic forgetting riskini azaltıyor, eğitilebilir parametre ve optimizer state'ini küçültüyor, T4'te iki yöntemi karşılaştırmayı mümkün kılıyor.

**S29. Neden full fine-tuning baseline'ı yok?**  
Kapsamı PEFT karşılaştırması olarak belirledik; full fine-tuning çok daha fazla parametre, optimizer state ve süre gerektirir. Adil bir full FT karşılaştırması gelecek çalışma; bu projede IA³ ve AdaLoRA'nın kendi trade-off'una odaklandık.

**S30. Head neden eğitiliyor?**  
Omurga ön eğitilmiş ama 12 sınıflı head rastgele başlatılıyor; `modules_to_save=["head"]` ile PEFT'in head'i dondurması engelleniyor. Head 768×12 + 12 = 9.228 parametre.

**S31. Neden 224×224 ve 14×14 patch?**  
EVA-02-Base/14'ün ön eğitim çözünürlüğü ve patch boyutu bu; ön eğitilmiş ağırlıklarla uyum için değiştirmedik. 14×14 patch, 224×224'te 16×16 token grid'i veriyor.

**S32. EVA-02 yerine CLIP encoder kullansaydınız?**  
CLIP de güçlü bir alternatif; ancak EVA-02 MIM ön eğitimi ince taneli görsel ayrımda güçlü ve timm'de Base/14 varyantı yönetilebilir. İki omurga arasında ablation yapmadık; bu bir sınırlılık/gelecek iş.

**S33. Neden daha büyük EVA-02 (Large) değil?**  
T4 16 GB'de iki yöntemi 20 epoch eğitmek ve adil karşılaştırma yapmak istedik. Large varyant daha fazla bellek/süre gerektirir; Base/14 zaten 85,8M parametreyle güçlü bir başlangıç.

### C. PEFT, IA³ ve AdaLoRA

**S34. PEFT nedir?**  
Parameter-efficient fine-tuning: ön eğitilmiş model ağırlıklarını dondurup yalnızca küçük, göreve özel parametreler ekleyerek/eğiterek uyarlama. Avantajları: az eğitilebilir parametre, düşük bellek, hızlı deney, daha az overfitting riski.

**S35. IA³ nedir?**  
“Infused Adapter by Inhibiting and Amplifying Inner Activations”: ara aktivasyonları öğrenilebilir ölçek vektörleriyle çarpar. Çok az parametreyle güçlü bir PEFT yöntemi; bizde yalnızca 89.100 eğitilebilir parametre var.

**S36. IA³ tam olarak neyi, nasıl ölçekliyor?**  
PEFT uygulamasında feedforward modüllerde (`mlp.fc1_g`, `mlp.fc1_x`, `mlp.fc2`) ölçek vektörü girişe uygulanır: şekil `(1, in_features)`, `x * scaling`. Dikkat projeksiyonlarında (`attn.q_proj`, `attn.k_proj`, `attn.v_proj`, `attn.proj`) ölçek çıkışa uygulanır: şekil `(out_features, 1)`. Bu ayrım `feedforward_modules` listesiyle belirlenir.

**S37. Neden feedforward'da girişe, dikkatte çıkışa?**  
Bu, PEFT'in IA³ katman uygulamasının tasarımı: IA³ “inner activations”ı ölçekler; feedforward modülleri giriş aktivasyonunu, dikkat projeksiyonları çıkış aktivasyonunu ölçekleyecek şekilde ele alınır. Biz PEFT'in doğrulanmış davranışını kullandık; modelin forward'ında bu şekiller geçerli.

**S38. IA³ parametre sayısı nasıl 89.100 çıkıyor?**  
Blok başına: dört dikkat projeksiyonu × 768 = 3.072; `fc1_g` 768 + `fc1_x` 768 + `fc2` 2.048 = 3.584; toplam 6.656. 12 blok × 6.656 = 79.872 adaptör. Head 9.228. Toplam 79.872 + 9.228 = **89.100**.

**S39. AdaLoRA nedir?**  
LoRA'nın düşük-rank güncellemesini dinamik rank bütçesiyle genişleten bir PEFT yöntemi. Her katmanda SVD benzeri A/E/B üçlüleri tutar; önem skorlarına göre eğitim sırasında rankları katmanlar arasında yeniden dağıtır. Sabit rank yerine göreve duyarlı bütçe kullanır.

**S40. A/E/B üçlüsü ne?**  
AdaLoRA, ağırlık güncellemesini düşük-rank `A` (r×in), `E` (r×1) ve `B` (out×r) üçlüsüyle parametreler; PEFT'te ek çıktı `(x · (A ⊙ E)^T · B^T)` biçiminde hesaplanır, yani `B diag(E) A` güncellemesi. `E` köşegen ölçek/tekil değer benzeri bileşendir; önem skoru bu üçlünün gradyan×ağırlık büyüklüğünden hesaplanır ve önemsiz üçlüler maskelenir.

**S41. AdaLoRA'da kaç eğitilebilir parametre var?**  
**2.111.484 / 87.879.516**; oran **%2,4027**. IA³'ün 89.100 parametresinin yaklaşık **23,7 katı**.

**S42. Rank bütçesi nasıl çalışıyor?**  
`init_r=12`, `target_r=8`; 84 hedef modül için başlangıç toplam rank 84×12 = **1008**, hedef 84×8 = **672**. `total_step=5.260` için `tinit=526` (ilk %10 bütçe ısınması; LR warmup değil), `tfinal=1.052` (son %20 ince ayar). Bütçe, `tinit` ile `total_step − tfinal = 4.208` arasında kübik bir eğriyle 1008'den 672'ye iner; bu aralıkta maske her `deltaT=10` adımda uygulanır. Son %20'de maske her adımda uygulanır ve bütçe 672'de sabitlenir.

**S43. Rank toplamı neden epoch 4 ve 11'de düşüp tekrar yükseliyor?**  
Logdaki `rank_sum`, sıfır olmayan `lora_E` girdilerinin sayısı. Maske güncellemeleri periyodik (her 10 adımda); maskeler arasında sıfırlanan üçlüler gradyanlarla yeniden sıfırdan farklı hale gelebiliyor. Bu yüzden epoch 4'te 883, epoch 11'de 687 gibi geçici değerler görülüyor; bunlar hedef bütçenin kendisi değil, maske güncelleme ara durumları. Son ince ayar fazında maske her adımda uygulandığı için 672'de oturuyor.

**S44. Neden hedefe epoch 17'de ulaşılıyor?**  
Son ince ayar fazı `total_step − tfinal = 5.260 − 1.052 = 4.208` adımında başlıyor. 16 epoch × 263 adım ≈ 4.208; yani epoch 17'nin başında bu eşik geçiliyor. O andan itibaren maske her adımda uygulanıyor ve rank toplamı 672'de sabitleniyor.

**S45. AdaLoRA ile LoRA arasındaki fark ne?**  
LoRA sabit ranklı A/B matrisleri kullanır; AdaLoRA rankı katmanlar arasında önem skorlarına göre dinamik dağıtır ve önemsiz üçlüleri maskeler. Yani AdaLoRA, “hangi katmana ne kadar kapasite” sorusunu eğitim sırasında cevaplar. Sabit ranklı LoRA baseline'ı bu projede yok; gelecek iş.

**S46. AdaLoRA neden daha yüksek test macro-F1 elde etti?**  
Dört etken: (1) 23,7× daha fazla eğitilebilir parametre; (2) IA³ kanal bazlı çarpımsal ölçekleme yaparken AdaLoRA düşük-rank A/B + E ile daha ifade gücü yüksek ağırlık güncellemesi öğreniyor; (3) 84 katmanda önem tabanlı dinamik rank dağıtımı; (4) AdaLoRA 20/20 epoch ve 5.258 adım tamamlarken IA³ 17/20 ve 4.470 adımda erken durdu. Ancak bütçeler eşit değil; farkı tek başına yönteme atfetmiyoruz.

**S47. Bu karşılaştırma adil mi?**  
Aynı veri, aynı split, aynı omurga, aynı seed ve aynı 20 epoch üst sınırı var; ancak eğitilebilir parametre (89.100 vs 2.111.484), gerçekleşen epoch (17 vs 20), optimizer adımı (4.470 vs 5.258) ve öğrenme oranı (1e-3 vs 5e-4) eşit değil. Bu nedenle “eşit bütçeli kontrollü deney” değil; gözlenen koşullarda AdaLoRA'nın daha yüksek skor aldığını raporluyoruz. Eşit bütçe gelecek iş.

**S48. IA³ neden erken durdu?**  
Validation macro-F1 epoch 13'te 0,9288 ile zirve yaptı; sonraki dört epoch'ta iyileşme olmadı (patience 4), bu yüzden epoch 17/20'de durdu. En iyi checkpoint epoch 13'ten alındı; test o checkpoint ile yapıldı.

**S49. AdaLoRA 20/20 tamamladı ama logda `early_stopped=True`; çelişki değil mi?**  
Değil. AdaLoRA'da early stopping, rank bütçesi son ince ayar fazına gelene kadar erteleniyor. En iyi epoch 16; 17-20 arası iyileşme yok, patience epoch 20'de doluyor. O anda zaten 20/20 tamamlanmış olduğu için gerçek bir erken durma yok; bayrak “patience doldu” anlamında true. Koşu 20/20 tamamlandı.

**S50. Neden iki yöntemde farklı batch size var?**  
IA³ batch 32 × grad accum 1; AdaLoRA batch 16 × grad accum 2. İkisinde de etkin batch 32, adım/epoch 263. Amaç T4 belleğinde kalmak; AdaLoRA'da daha küçük mikro-batch + 2 birikim, IA³'te daha büyük batch kullanıldı. Etkin batch aynı olduğu için optimizer adım sayısı eşit.

**S51. AdaLoRA daha fazla parametreye sahipken neden peak VRAM'i daha düşük?**  
Çünkü mikro-batch 16, IA³'te 32. Aktivasyon belleği mikro-batch ile ölçeklenir; AdaLoRA'nın adaptör parametreleri küçük, asıl fark aktivasyonlarda. Bu kontrollü bir bellek karşılaştırması değil; farklı batch/accumulation ayarlarının sonucu.

**S52. AdaLoRA neden 1,78× daha yavaş?**  
Toplam süre 5.304,4 s vs 2.982,3 s. AdaLoRA'da ek A/E/B matris işlemleri, önem skoru/rank allocator güncellemeleri ve 20 epoch (IA³ 17) var. Epoch başına süre de yaklaşık 1,51× daha uzun (265 s vs 175 s); yani hem epoch sayısı hem epoch maliyeti farkı büyütüyor.

**S53. Neden öğrenme oranları farklı?**  
IA³ 1e-3, AdaLoRA 5e-4; config'lerde yöntem bazlı seçildi. Bu eşit hiperparametre bütçesi değil; AdaLoRA'nın daha büyük adaptör kapasitesiyle daha düşük LR'de daha kararlı olduğu düşünüldü. Optimal LR taraması yapılmadı; sınırlılık.

**S54. `task_type=None` neden?**  
Timm modelleri Hugging Face `PreTrainedModel` değil; PEFT'in transformer task type'ları (`SEQ_CLS`, `FEATURE_EXTRACTION`) `input_ids` bekleyip timm forward'ını bozabiliyor. Bu yüzden generic `PeftModel` için `task_type=None` kullandık.

**S55. `modules_to_save=["head"]` ne yapıyor?**  
PEFT normalde omurga dışındaki yeni katmanları da dondurur; `modules_to_save` head'in eğitilebilir kalmasını ve adapter ile birlikte kaydedilmesini sağlar. Bu olmadan 12 sınıflı head öğrenmez.

**S56. Hedef modüller neden bu yedi katman?**  
Her blokta dikkat projeksiyonları (`attn.q_proj`, `attn.k_proj`, `attn.v_proj`, `attn.proj`) ve SwiGLU MLP (`mlp.fc1_g`, `mlp.fc1_x`, `mlp.fc2`). Bu yedi modül, bloğun hem dikkat hem MLP kapasitesini kapsıyor; 12 blokta 84 lineer katman. Timm EVA-02'de fused `qkv` veya `mlp.fc1` yok; doğru isimler bunlar.

**S57. Neden 84 katman?**  
12 transformer bloğu × 7 hedef modül = 84 lineer katman. Hem IA³ hem AdaLoRA aynı 84 katmanı adapte ediyor; karşılaştırmanın hedef yüzeyi aynı.

**S58. Neden LayerNorm'ları da adapte etmediniz?**  
Kapsamı lineer katman adaptörleriyle sınırladık; bu projede hem IA³ hem AdaLoRA için yedi lineer modül hedeflendi. LayerNorm adaptasyonu (ör. LayerNorm tuning veya LayerNorm'a ayrı adaptör ekleme) gelecek iş olabilir; şu anki karşılaştırma iki yöntemin lineer katman davranışına odaklı.

**S59. Toplam parametreler neden 85,9M ve 87,9M?**  
IA³: omurga + head + IA³ ölçekleri = 85.857.048. AdaLoRA: omurga + head + A/E/B adaptörleri = 87.879.516. Aradaki fark AdaLoRA'nın düşük-rank matrislerinden geliyor; eğitilebilir kısım ise 89.100 vs 2.111.484.

**S60. Head neden 9.228 parametre?**  
768 gizli boyut × 12 sınıf = 9.216 ağırlık; + 12 bias = 9.228. `nn.Linear(768, 12)`.

### D. Eğitim protokolü

**S61. Optimizer ve scheduler ne?**  
AdamW; yalnızca `requires_grad=True` parametreler. Weight decay 0.01, gradient clip 1.0. Cosine annealing + %5 warmup; label smoothing 0.1. AMP (FP16) açık.

**S62. Loss nedir?**  
Çok sınıflı cross-entropy; label smoothing 0.1. Sınıf ağırlığı yok çünkü train seti dengeli.

**S63. AMP nedir, neden kullandınız?**  
Automatic Mixed Precision: FP16 autocast + GradScaler; bellek ve hız avantajı. GradScaler overflow algılarsa o optimizer adımı atlanır; bizde IA³'te 1, AdaLoRA'da 2 adım atlandı. Atlanan adımda scheduler ve AdaLoRA allocator ilerletilmez; bu loglanır.

**S64. Kaç adım eğitildi?**  
263 optimizer adımı/epoch (8.400 / 32 = 262,5 → 263). Planlanan 20 × 263 = 5.260. IA³ 17 epoch × 263 − 1 atlanan = **4.470**; AdaLoRA 20 × 263 − 2 = **5.258**. Toplamda 2 adım AMP overflow nedeniyle atlandı; bu yüzden AdaLoRA planlanan 5.260 yerine 5.258 optimizer adımı tamamladı.

**S65. Checkpoint nasıl seçildi?**  
Her epoch validation macro-F1 hesaplandı; en iyi değer veren checkpoint `best/` altına kaydedildi. Test yalnızca bu en iyi checkpoint ile son değerlendirmede kullanıldı. Test seti model seçimi için kullanılmadı.

**S66. Early stopping nasıl çalışıyor?**  
Validation macro-F1 iyileşmezse sayaç artar; patience 4. IA³'te en iyi epoch 13, 14-17 arası iyileşme yok → epoch 17'de durdu. AdaLoRA'da en iyi epoch 16, 17-20 arası iyileşme yok; 20/20 tamamlandı, flag epoch 20'de true oldu.

**S67. Determinizm ve resume nasıl sağlandı?**  
Seed 42; cuDNN deterministic, benchmark kapalı; DataLoader generator ve RNG durumları checkpoint'e yazılıyor. Resume; yöntem, config, seed, split hash, batch/accumulation, toplam epoch ve kaynak kod hash'i eşleşirse kabul ediliyor. AdaLoRA'da allocator ve rank maskesi de checkpoint'te.

**S68. Test setini hiperparametre ayarı için kullandınız mı?**  
Hayır. Tüm seçimler validation macro-F1 ile yapıldı; test yalnızca son değerlendirme ve raporlanan metrikler için bir kez kullanıldı. Bu, test leakage'i önlemek için kritik.

**S69. Neden cross-validation yok?**  
Hesaplama maliyeti: EVA-02 + 20 epoch × 2 yöntem × 5 fold T4'te çok pahalı. Tek dondurulmuş split ve tek seed kullandık; bunu sınırlılık olarak belirtiyoruz. Gelecek çalışmada en az 3 seed (mümkünse 5-fold) öneriyoruz.

**S70. Hangi donanımda, ne kadar sürdü?**  
Tesla T4 (16 GB). IA³ 2.982,3 s (49 dk 42 s), peak 5,365 GiB; AdaLoRA 5.304,4 s (88 dk 24 s), peak 3,108 GiB. Toplam iki koşu yaklaşık 2,3 saat.

**S71. Neden 20 epoch?**  
Config'de üst sınır 20; T4 bütçesi ve yakınsama beklentisi. IA³ 17'de erken durdu; AdaLoRA 20'yi tamamladı. Daha uzun eğitim AdaLoRA için marjinal olabilirdi ama denenmedi.

**S72. Neden sınıf ağırlığı veya sampler yok?**  
Train seti sınıf başına 700 görüntüyle dengeli; sampler/ağırlık gereksiz. Epoch içinde shuffle kullanılıyor; loss sınıf ağırlığı içermiyor.

**S73. Gradient clipping neden?**  
Transformer/PEFT eğitiminde patlayan gradyanlara karşı stabilite; norm 1.0 ile kırpılıyor. AMP ile birlikte standart bir güvenlik önlemi.

**S74. Label smoothing neden?**  
Aşırı güveni azaltıp genellemeyi desteklemek için 0.1 label smoothing. Küçük veri setinde overfitting riskini hafifletiyor; agresif değil.

### E. Sonuçlar ve istatistik

**S75. Neden ana metrik macro-F1?**  
Her sınıfa eşit ağırlık veriyor; sınıf bazlı hataları ve dengesiz davranışı cezalandırıyor. Test seti dengeli olduğu için accuracy ile yakın, ama macro-F1 yine de sınıf-bazlı performansı daha iyi özetliyor. Accuracy, balanced accuracy, weighted F1 ve Cohen's kappa'yı da raporladık.

**S76. Nihai sonuçlar ne?**  
IA³ test macro-F1 **0,9257** (accuracy 0,9267; balanced 0,9267; kappa 0,9200). AdaLoRA **0,9457** (accuracy 0,9461; balanced 0,9461; kappa 0,9412). Fark **+0,0201** (2,01 pp), AdaLoRA lehine.

**S77. Güven aralığı ve p-değeri ne?**  
Eşleştirilmiş bootstrap %95 GA **[0,0098; 0,0297]** (1.000 örnek, seed 42). McNemar istatistiği **15,013**, p = **0,000107**. GA sıfırı içermiyor; bu test kümesinde fark istatistiksel olarak anlamlı.

**S78. McNemar testi tam olarak neyi test ediyor?**  
Aynı test görüntülerinde iki modelin doğru/yanlış sonuçlarını eşleştiriyor; yalnızca birinin doğru olduğu “discordant” çiftlere bakıyor. Tablo: IA³ doğru/AdaLoRA yanlış 21; IA³ yanlış/AdaLoRA doğru 56; ikisi de doğru 1.647; ikisi de yanlış 76. 56 vs 21 farkı AdaLoRA lehine.

**S79. p = 0,000107 ne anlama geliyor, ne anlama gelmiyor?**  
Null hipotez (iki modelin hata eğilimi aynı) altında gözlenen kadar büyük bir discordance farkının olasılığı çok düşük. “AdaLoRA'nın popülasyonda kesin daha iyi olduğu” anlamına gelmez; tek test seti/tek seed'lik bir karşılaştırma. İstatistiksel anlamlılık ile pratik/genellenebilir üstünlük ayrı şeyler.

**S80. Fark istatistiksel olarak anlamlı ama pratik olarak önemli mi?**  
+2,01 pp ve GA alt sınırı ~0,98 pp; bu test setinde anlamlı ve orta düzeyde pratik. Ancak 23,7× parametre ve 1,78× süre maliyeti var; uygulamaya göre IA³'ün parametre verimliliği daha cazip olabilir. “Anlamlı” ile “her bağlamda tercih edilmeli” aynı değil.

**S81. Çoklu karşılaştırma düzeltmesi yaptınız mı?**  
Hayır; tek ana karşılaştırma (IA³ vs AdaLoRA) yaptık. Çok sayıda model/seed/metrik üzerinden seçim yapmadığımız için Bonferroni/FDR uygulamadık. Yine de tek test seti ve tek seed sınırlılığı geçerli.

**S82. Neden McNemar, neden t-test değil?**  
Çıktılar aynı görüntüler üzerinde eşleştirilmiş ikili doğru/yanlış; McNemar bu paired binary tasarıma uygun. Sürekli macro-F1 farkı için normalite varsayımı yapmak istemediğimizden t-testi yerine bootstrap GA verdik.

**S83. Neden bootstrap? Referansı ne?**  
Macro-F1 farkının örnekleme dağılımı için normallik varsayımı yapmak istemedik. Aynı 1.800 test görüntüsü üzerinde **eşleştirilmiş (paired)** yeniden örnekleme yaptık: görüntüleri 1.000 kez yerine koyarak yeniden örnekledik, her örnekte iki modelin macro-F1 farkını hesapladık, %2,5/%97,5 yüzdeliklerini aldık (seed 42). Sonuç %95 GA **[0,0098; 0,0297]**. Kaynaklar: Efron & Tibshirani (1993), *An Introduction to the Bootstrap*; Dietterich (1998), *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*; McNemar (1947) eşleştirilmiş ikili test için.

**S84. Sınıf bazlı en zayıf nokta ne?**  
Leptocylindrus: IA³ F1 **0,8100**, AdaLoRA **0,8702**. İnce filamentli morfoloji, Rhizosolenia/Cerataulina/Guinardia ile karışabiliyor. En sık karışmalar: IA³'te dino30→Thalassiosira 16, Leptocylindrus→Rhizosolenia 14; AdaLoRA'da dino30→Thalassiosira 15, Leptocylindrus→Cerataulina 10 (ortak Rhizosolenia 8).

**S85. Hata sayıları ve discordance ne?**  
IA³ 132/1.800 yanlış; AdaLoRA 97/1.800. McNemar tablosunda AdaLoRA, IA³'ün yanlış yaptığı 56 görüntüyü doğru yapıyor; IA³ ise AdaLoRA'nın yanlış yaptığı 21 görüntüyü doğru yapıyor. Net kazanç 35 görüntü.

**S86. Cohen's kappa ne gösteriyor?**  
Şans eseri anlaşmayı hesaba katan uyum ölçüsü. IA³ 0,9200, AdaLoRA 0,9412; ikisi de yüksek (neredeyse mükemmel) aralıkta. Kappa, accuracy'yi şans düzeltmesiyle tamamlar.

**S87. Balanced accuracy neden accuracy ile aynı?**  
Test seti sınıf başına 150 görüntüyle tam dengeli; balanced accuracy sınıf recall'larının ortalaması, accuracy ise genel doğruluk. Dengeli sette çok yakın/aynı çıkıyor. Yine de raporlamak, dengesizlik olsaydı farkı görmek için önemli.

**S88. Validation-test gap nasıl?**  
IA³ 0,9288 → 0,9257 (−0,32 pp); AdaLoRA 0,9493 → 0,9457 (−0,36 pp). Küçük farklar; belirgin overfitting sinyali yok. Yine de tek split/tek seed olduğu için genelleme iddiası yok.

**S89. Neden en iyi epoch 13/16, son epoch değil?**  
Validation macro-F1 bu epoch'larda zirve yaptı; sonrasında plato. Checkpoint en iyi validation skoruna göre seçildi; test son epoch yerine en iyi checkpoint ile yapıldı. Bu, erken durma/checkpoint seçiminin standart mantığı.

**S90. “AdaLoRA daha iyi” diyebilir miyiz?**  
Bu veri, split ve bütçe koşullarında gözlenen test macro-F1 AdaLoRA lehine ve istatistiksel olarak anlamlı. Ancak eşit parametre/epoch/LR bütçesi yok; nedensel veya evrensel bir “AdaLoRA üstündür” iddiası kuramayız. Doğru ifade: “Bu koşullarda AdaLoRA daha yüksek skor aldı; farkın ne kadarının kapasite, ne kadarının optimizasyon bütçesi olduğu ayrıştırılmadı.”

**S91. Weighted F1 neden macro-F1 ile aynı?**  
Test seti dengeli (her sınıf 150); weighted F1 destek sayılarıyla ağırlıklandırıldığı için macro-F1'e eşit çıkıyor. Dengesiz sette ayrışırdı; ikisini de raporlamak şeffaflık sağlıyor.

**S92. Accuracy 0,9267 iken macro-F1 neden 0,9257?**  
Accuracy tüm görüntülerin doğruluk oranı; macro-F1 sınıf bazlı F1'lerin ortalaması. Sınıf bazlı precision/recall farkları küçük bir sapma yaratıyor. İkisi de aynı hikâyeyi destekliyor.

### F. XAI ve hata analizi

**S93. Grad-CAM'de hedef katman neden `blocks[-1].norm1`?**  
Son transformer bloğunun dikkat öncesi LayerNorm'u; yüksek seviyeli, anlamsal özellikler taşıyor. Grad-CAM için son katmanlar genellikle sınıfa özgü yerelleştirme sağlar. PEFT sarmalayıcısı nedeniyle yol `base_model.model.blocks[-1].norm1`.

**S94. Grad-CAM ne gösteriyor, ne göstermiyor?**  
Modelin tahmin için hangi bölgelere daha çok duyarlı olduğunu gösteren yerelleştirme haritası. Nedensellik kanıtı değil; biyolojik olarak “model bu özelliği kullanıyor” demek için yeterli değil. Uzman yorumu ve ek test gerekir.

**S95. Neden yanlış örnekleri de gösterdiniz?**  
Yalnızca doğru örnekler seçmek yanıltıcı olurdu; hata galerisi ve Grad-CAM'in yanlış örnekleri, modelin sınırlarını ve karışma desenlerini gösteriyor. Görseller temsili; tam liste `results/tables/error_analysis_*.csv` içinde.

**S96. En zayıf sınıf neden Leptocylindrus?**  
Olası nedenler: ince, uzun filamentli morfoloji; Rhizosolenia, Cerataulina ve Guinardia ile görsel olarak benzeyebiliyor. Düşük çözünürlük/örtüşme ve sınıf içi varyasyon da etkili olabilir. AdaLoRA bu sınıfta 0,8702 ile IA³'ün 0,8100'ünün üzerine çıkıyor.

**S97. dino30 ile Thalassiosira neden karışıyor?**  
Olası neden: bazı örneklerde küçük/yuvarlak formlar ve düşük çözünürlük, ayırt edici detayları zayıflatıyor. En sık karışma çifti; IA³ 16, AdaLoRA 15. Bu, veri/çözünürlük sınırlılığına işaret ediyor.

**S98. Hata galerisi nasıl seçildi?**  
Test tahminlerinden yanlışları aldık; en sık karışma çiftlerinden ikişer örnek ve kalan sınıflardan temsili örneklerle 12 görüntü seçtik. Görüntüler SHA-256 ile doğrulandı; `source_split` orijinal HF split'i, bizim `split=test` filtremiz geçerli.

**S99. Hata galerisindeki `source_split=train` sızıntı mı?**  
Hayır. `source_split`, HF aynasındaki orijinal split adı; bizim dondurulmuş `split` sütunumuz ayrı. Tahmin CSV'si yalnızca `data/splits.csv` içindeki `split=test` satırlarını içeriyor; galeri de bu test tahminlerinden seçiliyor. İsim benzerliği kafa karıştırabilir.

**S100. Grad-CAM'i nicel olarak değerlendirdiniz mi?**  
Hayır; bu projede nitel yerelleştirme/teşhis amaçlı kullandık. IoU, pointing game veya deletion/insertion gibi nicel XAI metrikleri gelecek iş. Bu yüzden Grad-CAM'i “kanıt” değil “ipucu” olarak sunuyoruz.

### G. Sınırlılıklar, gelecek iş ve genel

**S101. En büyük sınırlılıklar neler?**  
Küçük HF aynası ve 12 sınıf; lisans/erişim belirsizliği; cruise/grup metadata'sı olmadığı için grup-bazlı sızıntı riski; tek seed/tek split; IA³'ün 17/20'de erken durması; eşit olmayan parametre/epoch/adım/LR bütçeleri; ImageNet vs CLIP normalizasyon farkı; dış doğrulama yok; Grad-CAM nedensellik değil.

**S102. Gelecek çalışma olarak ne öneriyorsunuz?**  
(1) IA³'yü 20 epoch'a tamamlamak; (2) AdaLoRA parametre bütçesini IA³'e yaklaştırıp eşit bütçeli karşılaştırma; (3) en az 3 seed/5 fold; (4) tam WHOI arşivi ve grup metadata'sıyla sızıntı kontrollü split; (5) bağımsız veri kaynağında dış doğrulama; (6) CLIP normalizasyonuyla karşılaştırma; (7) full fine-tuning ve sabit ranklı LoRA baseline'ları.

**S103. Neden tam WHOI arşivini kullanmadınız?**  
Tam WHOI arşivi daha geniş ve daha fazla sınıf içeriyor; T4'te iki yöntemi 20 epoch eğitmek ve tek seed'lik kontrollü karşılaştırma yapmak için 12 sınıflık dengeli alt küme seçtik. Daha büyük veri, daha güçlü genelleme için gelecek iş.

**S104. Sonuçlar başka veri setlerine genellenir mi?**  
Bilinmiyor; dış doğrulama yapmadık. Farklı mikroskop/çözünürlük/boyama koşullarında performans düşebilir. Bu yüzden “araştırma prototipi” diyoruz; klinik/ekolojik karar aracı değil.

**S105. Sahada kullanılabilir mi?**  
Uzman destekli bir prototip olarak düşünülebilir; tek başına karar verici değil. Lisans, veri kalitesi, grup sızıntısı, dış doğrulama ve uzman incelemesi tamamlanmadan operasyonel kullanım sorumlu olmaz.

**S106. Projenin özgün katkısı ne?**  
EVA-02-Base üzerinde IA³ ve AdaLoRA'nın 12 sınıflı fitoplankton sınıflandırmasında sistematik, tekrar üretilebilir karşılaştırması; gerçek T4 koşuları, sınıf bazlı hata analizi, Grad-CAM ve istatistiksel belirsizlik raporlaması. Yeni bir mimari iddiası değil; uygulama/karşılaştırma katkısı.

**S107. Ekip görev dağılımı neydi?**  
Eyüp Cankat Sümer: model & PEFT + teknik entegrasyon. Salih Emre Kesici: veri & eğitim döngüsü. Buse Gündüz: değerlendirme, XAI & istatistik. Yusuf Karaman: dokümantasyon, sunum & teslim. Hepimiz kod incelemesi ve sunum provasında yer aldık.

**S108. En zor kısım neydi?**  
AdaLoRA'nın rank bütçesi/allocator durumunun resume ile tutarlılığı; veri sızıntısı kontrolleri; ImageNet vs CLIP normalizasyon farkının fark edilmesi; T4 belleğinde iki koşuyu yönetmek. Bunları log/checkpoint ve testlerle çözdük.

**S109. Bu projeden ne öğrendiniz?**  
PEFT'te parametre verimliliği ile kapasite arasındaki trade-off'u; istatistiksel anlamlılığın tek başına yeterli olmadığını; veri sızıntısı/normalizasyon gibi detayların sonuçları etkileyebileceğini; tekrar üretilebilir log/checkpoint disiplinini.

**S110. Daha fazla hesaplama gücünüz olsaydı ne yapardınız?**  
Çoklu seed/fold, tam WHOI arşivi, eşit parametre/epoch bütçeli deneyler, full fine-tuning ve LoRA baseline'ları, daha büyük EVA-02 varyantı, CLIP normalizasyonu ablasyonu ve dış veri doğrulaması.

**S111. Sunum neden 10 dakika?**  
Akış: motivasyon/veri (~2 dk), model/PEFT (~3 dk), sonuç/istatistik (~3 dk), hata analizi/sınırlılık (~2 dk). Her ekip üyesi kendi alanını anlatıyor; 9:30 anlatım + 0:30 pay.

### H. Sunum geri bildirimi sonrası ek sorular

**S112. “Gradient augmentation” tam olarak nedir, ne zaman ve neden yapılıyor?**  
Ayrı bir gradient augmentation işlemi yoktur; bu ifadeyle kastedilen **eğitim girdilerine online veri augmentasyonudur**. Zamanlama: her epoch'ta DataLoader eğitim örneklerini okurken, letterbox sonrası ve tensöre çevrilmeden önce; split işleminden sonra yalnızca train kümesine uygulanır. İşlemler yatay/dikey çevirme, 180° rotasyon, parlaklık/kontrast ±0,15. Amaç: sınırlı veride çeşitlilik ve konum/değişim değişmezliği. Validation ve test'e uygulanmaz; gradyanlara ayrıca müdahale etmez.

**S113. Bootstrap neden tercih edildi, hangi kaynaklara dayanıyor?**  
Aynı 1.800 görüntü üzerinde iki modelin tahminleri eşleştirilmiş (paired) olduğu için yeniden örneklemeyi görüntü bazında birlikte yapıyoruz; bu, iki model arasındaki korelasyonu korur. Normallik varsayımı yok; 1.000 örnek, seed 42, %95 GA [0,0098; 0,0297]. Kaynaklar: Efron & Tibshirani (1993), Dietterich (1998), McNemar (1947).

**S114. 768 boyut ne anlama geliyor?**  
Her token için 768 sayılık temsil vektörü (257 token × 768). Her blokta çok başlı dikkat 768'i 12 başa böler (12 × 64); SwiGLU MLP 768 → 2048 → 768 genişletip geri indirir; sınıflandırma head'i 768 → 12 çıktı üretir.

**S115. Hangi adaptasyon kullanıldı?**  
Ön eğitilmiş EVA-02 gövdesi donduruldu; yalnızca adaptörler (IA³ veya AdaLoRA) ve 12 sınıflı head (768×12 + 12 = 9.228 parametre) eğitildi. Hedef her blokta 7 lineer katman: `attn.q_proj`, `attn.k_proj`, `attn.v_proj`, `attn.proj`, `mlp.fc1_g`, `mlp.fc1_x`, `mlp.fc2`; 12 × 7 = 84 katman. `modules_to_save=["head"]`, `task_type=None`.

**S116. IA³ diyagramı nasıl işliyor?**  
IA³'te öğrenilebilir ölçek vektörü ara aktivasyona element-wise çarpılır: `h ← ℓ ⊙ h`. Feedforward katmanlarında (`mlp.fc1_g`, `mlp.fc1_x`, `mlp.fc2`) ölçek girişe uygulanır (şekiller 1×768, 1×768, 1×2048); dikkat projeksiyonlarında (`attn.q/k/v/proj`) ölçek çıkışa uygulanır (768×1). Blok başına 6.656, 12 blokta 79.872 adaptör + 9.228 head = 89.100 parametre.

**S117. Slaytlardaki sayılar ne anlatıyor?**  
IA³ 89.100 / 85.857.048 = %0,1038; AdaLoRA 2.111.484 / 87.879.516 = %2,4027. 23,7× = 2.111.484 / 89.100; 1,78× = 5.304,4 / 2.982,3 s. Test macro-F1 0,9257 vs 0,9457; fark +0,0201 (2,01 pp); GA [0,0098; 0,0297]; McNemar 15,013, p=0,000107. Peak VRAM 5,365 vs 3,108 GiB (mikro-batch 32 vs 16). Sınıf bazlı en zayıf Leptocylindrus 0,8100 → 0,8702; en güçlü Thalassionema 0,9900 → 0,9967. Toplam test hatası 132 → 97.

**S118. AdaLoRA rankı katman ve epoch bazında nasıl değişiyor?**  
Epoch bazında gerçek log: 1–3 → 1008; 4 → 883 (min 3); 5–10 → 1008; 11 → 687 (min 0); 12–16 → 1008; 17–20 → 672 (min 0, max 12). Epoch 4 ve 11 geçici maske durumlarıdır; 17'de hedef 672'ye oturur. **Katman bazlı rank dağılımı/geçmişi loglanmadı ve repoda yoktur**; bu yüzden katman bazlı değer gösterilmedi ve uydurulmadı. Görebildiğimiz min 0 (bazı katmanların ranki sıfırlanabiliyor) ve max 12'dir. Katman bazlı grafik için eğitimi modül bazlı rank kaydıyla yeniden çalıştırmak gerekir.

**S119. AdaLoRA'nın matematiksel ifadesi nedir?**  
`W = W₀ + ΔW`, `ΔW = P Λ Q`; `W₀` dondurulmuş ağırlık, `P` (d₁×r), `Λ = diag(λ)` (r×r), `Q` (r×d₂). PEFT uygulamasında `A`, `E` (λ), `B` üçlüsüne karşılık gelir. Önem skoru `s_i = |λ_i| · (‖∂L/∂P_i‖² + ‖∂L/∂Q_i‖²)` EMA ile yumuşatılır; diklik düzenleyicisi `R(P,Q) = ‖PᵀP − QᵀQ‖_F²` toplam kayba `γ·R` olarak eklenir. Düşük skorlu rank'ler budanır/maskelenir.

**S120. Sınıf bazlı değerler ve konfüzyon matrisi karşılaştırması nasıl?**  
Sınıf F1 (IA³ → AdaLoRA): Thalassionema 0,9900→0,9967; Thalassiosira 0,8954→0,9121; Cylindrotheca 0,9732→0,9867; Prorocentrum 0,9615→0,9770; Cerataulina 0,9200→0,9205; pennate 0,9290→0,9495; Leptocylindrus 0,8100→0,8702; Chaetoceros 0,9605→0,9642; dino30 0,8772→0,9003; Chaetoceros_didymus_flagellate 0,9833→0,9832; Guinardia_delicatula 0,9295→0,9515; Rhizosolenia 0,8784→0,9369. Konfüzyon matrisi (satır gerçek, sütun tahmin; her sınıf 150 test): IA³ 1.668 doğru / 132 hata, AdaLoRA 1.703 doğru / 97 hata. McNemar tablosu: ikisi doğru 1.647; IA³ doğru/AdaLoRA yanlış 21; IA³ yanlış/AdaLoRA doğru 56; ikisi de yanlış 76.

**S121. Hata grafiği ne gösteriyor?**  
En sık 7 karışma çifti (IA³ → AdaLoRA yanlış sayısı): dino30→Thalassiosira 16→15; Leptocylindrus→Rhizosolenia 14→8; Leptocylindrus→Cerataulina 8→10; Thalassiosira→dino30 9→7; Rhizosolenia→Leptocylindrus 10→5; Leptocylindrus→Guinardia_delicatula 7→7; dino30→Prorocentrum 9→3. Tek kötüleşen çift Leptocylindrus→Cerataulina'dır.

**S122. Optimizasyon oranları ve hiperparametreler neler?**  
AdamW; learning rate IA³ 1e-3, AdaLoRA 5e-4; weight decay 0,01; cosine annealing + %5 warmup; label smoothing 0,1; gradient clip 1,0; AMP açık. AdaLoRA ayrıca `lora_alpha=16`, `lora_dropout=0.05`, `deltaT=10`, `init_r=12`, `target_r=8`. LR taraması yapılmadı; farklı LR yöntem bazlı seçildi ve sınırlılık olarak raporlandı.

**S123. Validation nasıl yapıldı?**  
Validation 1.800 görüntü (12 × 150); augmentasyon yok, yalnızca letterbox + ImageNet normalizasyonu. Her epoch sonunda validation macro-F1 hesaplanır; en iyi checkpoint `best/` altına kaydedilir (IA³ epoch 13: 0,9288; AdaLoRA epoch 16: 0,9493). Test 1.800 görüntüde yalnızca son değerlendirmede bir kez kullanılır; test seti model seçimi için kullanılmadı.

**S124. Batch size farkı ve gradient accumulation 1/2 neden?**  
IA³ mikro-batch 32, birikim 1; AdaLoRA mikro-batch 16, birikim 2. AdaLoRA'da daha küçük mikro-batch T4 belleğinde kalmak içindir; gradyanlar 2 mini-batch boyunca biriktirilip tek optimizer adımı atılır. Böylece iki yöntemde etkin batch 32, adım/epoch 263 (8.400/32 = 262,5 → 263), planlanan toplam 5.260 adım olur. AMP overflow'da IA³'te 1, AdaLoRA'da 2 adım atlandı (`global_step` 4.470 vs 5.258).

**S125. Performans iyileştirme önerileri neler?**  
(1) Bütçeyi eşitle: IA³'yü 20 epoch'a tamamla, aynı epoch/adım ve LR taraması. (2) Normalizasyonu düzelt: EVA-02'nin beklediği CLIP mean/std ile yeniden eğit ve ImageNet ile karşılaştır. (3) Zor sınıflara odaklan: Leptocylindrus, Rhizosolenia, dino30 için daha fazla örnek/çözünürlük, hedefli augmentasyon ve sınıf bazlı hata analizi. (4) Genellemeyi test et: en az 3 seed, grup-bazlı split, dış veri doğrulaması; full fine-tuning ve sabit ranklı LoRA baseline'ları.

**S126. Neden her metriği sunuyorsunuz?**  
Accuracy genel doğru oranı verir; macro-F1 ana metrik olarak 12 sınıfın F1'ine eşit ağırlık verir ve zayıf sınıf hatalarını cezalandırır; balanced accuracy recall ortalamasıdır; Cohen's kappa şans düzeltmeli uyumu gösterir. Sınıf bazlı precision/recall/F1 hangi sınıfta sorun olduğunu; konfüzyon matrisi hataların hangi sınıflar arasında yoğunlaştığını; bootstrap GA ve McNemar farkın belirsizliğini/istatistiksel anlamlılığını; parametre/süre/VRAM ise maliyet tarafını raporlar. Her metrik farklı bir soruya cevap verir.

**S127. Sınıf bazlı precision ve recall değerleri neler?**  
En zayıf Leptocylindrus: IA³ P 0,8760, R 0,7533, F1 0,8100; AdaLoRA P 0,9185, R 0,8267, F1 0,8702. Rhizosolenia: IA³ P 0,8904, R 0,8667, F1 0,8784; AdaLoRA P 0,9338, R 0,9400, F1 0,9369. dino30: IA³ P 0,9259, R 0,8333, F1 0,8772; AdaLoRA P 0,9291, R 0,8733, F1 0,9003. Thalassiosira: IA³ P 0,8782, R 0,9133, F1 0,8954; AdaLoRA P 0,8917, R 0,9333, F1 0,9121. Tam tablolar `results/tables/classification_report_*.csv` ve `results/metrics/*_test.json` içinde.

**S128. Katman bazlı rank neden yok, nasıl eklenir?**  
Eğitim logunda `adalora_rank_history` yalnızca epoch bazlı toplam `rank_sum` ile `rank_min`/`rank_max` tutuyor; modül bazlı `rank_pattern` veya katman başına geçmiş kaydedilmedi, tam eğitim checkpoint'leri de repoda değil (yalnızca smoke/dryrun checkpoint'leri var). Eklemek için `scripts/train.py` içinde her maske güncellemesinde modül adı başına etkin rank kaydı eklenip eğitim yeniden çalıştırılmalı. Uydurma katman bazlı değer üretmedik.

---

## 4. Sayısal sorulara tek satırlık cevaplar

| Soru | Cevap |
| :--- | :--- |
| Neden 84 katman? | 12 blok × 7 modül |
| Neden 1008 rank? | 84 × 12 (`init_r`) |
| Neden 672 rank? | 84 × 8 (`target_r`) |
| Neden 9.228 head? | 768 × 12 + 12 |
| Neden 79.872 IA³ adaptörü? | 12 × 6.656 |
| Neden 89.100 eğitilebilir? | 79.872 + 9.228 |
| Neden 23,7×? | 2.111.484 / 89.100 |
| Neden 1,78× süre? | 5.304,4 / 2.982,3 |
| Neden 2,01 pp? | 0,9457 − 0,9257 |
| Neden 1.800 test? | 12 × 150 |
| Neden 1.800 validation? | 12 × 150 |
| Neden 8.400 train? | 12 × 700 |
| Neden 12.000 toplam? | 12 × 1.000 |
| Neden 263 adım/epoch? | 8.400 / 32 = 262,5 → 263 |
| Neden 5.260 planlanan adım? | 20 × 263 |
| Neden IA³ 4.470? | 17 × 263 − 1 atlanan |
| Neden AdaLoRA 5.258? | 20 × 263 − 2 atlanan |
| Neden 526 / 1.052? | 5.260'ın %10 / %20'si |
| Neden 4.208? | 5.260 − 1.052 |
| Neden epoch 17? | 16 × 263 ≈ 4.208 |
| Neden 0,1038%? | 89.100 / 85.857.048 |
| Neden 2,4027%? | 2.111.484 / 87.879.516 |
| Neden accuracy 0,9267? | 1.668 / 1.800 |
| Neden AdaLoRA accuracy 0,9461? | 1.703 / 1.800 |
| Neden IA³ 132 hata? | 1.800 − 1.668 |
| Neden AdaLoRA 97 hata? | 1.800 − 1.703 |
| Neden McNemar 15,013? | Discordant 21 vs 56; continuity correction |
| Neden p = 0,000107? | McNemar testi |
| Neden GA [0,0098; 0,0297]? | 1.000 bootstrap, %2,5–%97,5 |
| Neden kappa 0,9200 / 0,9412? | Şans düzeltilmiş uyum |
| Neden weighted F1 = macro-F1? | Test seti dengeli |
| Neden 5,365 / 3,108 GiB? | T4 peak VRAM; batch 32 vs 16 |
| Neden 2.982,3 / 5.304,4 s? | Gerçek T4 koşu süreleri |
| 768 ne demek? | Her token için 768 sayılık vektör; dikkat 12×64; SwiGLU 768→2048→768 |
| Neden 257 token? | 224/14 = 16 → 16×16 = 256 patch + 1 [CLS] |
| Neden 84 modül? | 12 blok × 7 lineer katman (4 dikkat + 3 MLP) |
| Rank epoch 4 / 11? | 883 (min 3) / 687 (min 0) geçici maske durumları |
| Rank epoch 17–20? | 672 (min 0, max 12) hedef bütçe |
| Kalan hata? | IA³ 132, AdaLoRA 97 (1.800 testte) |
| Tek kötüleşen çift? | Leptocylindrus→Cerataulina 8→10 |
| Sınıf bazlı en zayıf? | Leptocylindrus F1 0,8100 → 0,8702 |

---

## 5. Tuzak ve eleştirel sorular

**T1. “AdaLoRA daha iyi, o zaman IA³ gereksiz mi?”**  
Hayır. IA³ 89.100 parametreyle 0,9257; AdaLoRA 2.111.484 parametreyle 0,9457. IA³ 23,7× daha küçük bütçeyle güçlü bir verimlilik alternatifi. Seçim; bellek, süre, doğruluk ve dağıtım kısıtlarına bağlı. “Daha yüksek skor” tek başına “her yerde daha iyi” demek değil.

**T2. “Aynı parametre/epoch bütçesiyle de AdaLoRA kazanır mı?”**  
Bilmiyoruz; bu projede eşit bütçeli deney yok. AdaLoRA'nın kapasitesi ve dinamik rank dağıtımı avantaj olabilir, ancak IA³ 20 epoch'a tamamlanırsa fark kapanabilir. Bu yüzden gelecek işte eşit bütçeli karşılaştırma öneriyoruz.

**T3. “Bu sonuçlar SOTA mı?”**  
Hayır; SOTA iddiamız yok. 12 sınıflı küçük bir mirror, tek seed ve dış doğrulama yok. Katkı, EVA-02 üzerinde iki PEFT yönteminin tekrar üretilebilir karşılaştırması ve dürüst belirsizlik raporlaması.

**T4. “Neden full fine-tuning veya sabit ranklı LoRA baseline'ı yok?”**  
Kapsamı IA³ vs AdaLoRA olarak belirledik; full FT ve LoRA ek maliyet/deney gerektirir. Bu bir sınırlılık; gelecek çalışmada eklenmeli. Mevcut sonuçlar yalnızca bu iki yöntem arasındaki gözlemi destekler.

**T5. “Test setine göre hiperparametre ayarladınız mı?”**  
Hayır. Tüm seçimler validation macro-F1 ile yapıldı; test yalnızca son değerlendirmede bir kez kullanıldı. Bu, raporun tekrar üretilebilirlik bölümünde de belirtiliyor.

**T6. “Normalizasyon yanlışsa sonuçlar geçersiz mi?”**  
İç karşılaştırma geçerli: iki yöntem de aynı ImageNet normalizasyonunu kullandı. Ancak mutlak performans, EVA-02'nin beklediği CLIP normalizasyonuna göre suboptimal olabilir. Bunu sınırlılık olarak raporladık; tamamlanmış koşuları yeniden eğitmedik.

**T7. “AdaLoRA daha fazla parametreye sahipken neden VRAM'i düşük?”**  
Mikro-batch 16 (IA³'te 32) kullandık; aktivasyon belleği mikro-batch ile ölçekleniyor. Bu, AdaLoRA'nın “daha az bellek tükettiği” anlamına gelmez; farklı batch/accumulation ayarının sonucu. Kontrollü bellek karşılaştırması yapmadık.

**T8. “Logda `early_stopped=True` ama 20/20; hangisi doğru?”**  
20/20 doğru. AdaLoRA'da early stopping son ince ayar fazına erteleniyor; patience epoch 20'de dolduğu için bayrak true oldu, ama durdurulacak epoch kalmamıştı. Gerçek erken durma yok.

**T9. “Rank toplamı neden 1008 → 883 → 1008 → 687 → 1008 → 672 gibi zıplıyor?”**  
Bunlar hedef bütçenin kendisi değil; maskelerin periyodik uygulanması (her 10 adım) ve aradaki gradyan güncellemeleriyle sıfırlanan üçlülerin yeniden aktifleşmesi. Son %20'de maske her adımda uygulandığı için 672'de sabitleniyor. Rapor/sunumda “geçici mask güncelleme durumları” olarak açıkladık.

**T10. “Neden 12 sınıf, neden 1.000 görüntü?”**  
12 sınıf, aynadaki en sık ve hedef dışı etiketlerden arındırılmış sınıflar; 1.000, seçilen dengeli alt kümede sınıf başına görüntü sayısı. 12.000 görüntü, T4 bütçesinde iki yöntemi karşılaştırmak için yeterli ve yönetilebilir. Daha fazla sınıf/veri gelecek iş; tam arşivde sınıf dağılımı dengesiz olabilir.

**T11. “Neden EVA-02-Base, neden ViT-B/14?”**  
Güçlü MIM ön eğitimi, timm desteği ve 85,8M/23,2 GMACs ile T4 uygunluğu. Daha büyük varyantlar bütçeyi aşıyor; daha küçük varyantlar kapasiteyi düşürebilir. Ablation yapmadık; bu bir sınırlılık.

**T12. “Grad-CAM modelin gerçekten biyolojik özelliklere baktığını kanıtlıyor mu?”**  
Hayır. Grad-CAM yalnızca tahmine duyarlı bölgeleri gösterir; nedensellik veya biyolojik doğrulama değil. Uzman incelemesi, nicel XAI metrikleri ve dış doğrulama gerekir. Sunumda da “ipucu, kanıt değil” diyoruz.

**T13. “Tek seed ile istatistiksel test yapmak anlamlı mı?”**  
McNemar, aynı test görüntüleri üzerinde iki modelin eşleştirilmiş hatalarını test ediyor; bu, tek split içinde geçerli. Ancak seed/split değişkenliğini kapsamıyor; popülasyon düzeyinde genelleme için çoklu seed/fold gerekir. Bunu açıkça belirtiyoruz.

**T14. “Neden 20 epoch, neden erken durma yoksa daha uzun eğitmediniz?”**  
20 epoch config'de üst sınır; IA³ 17'de erken durdu, AdaLoRA 20'yi tamamladı. Daha uzun eğitim AdaLoRA için marjinal olabilirdi ama denenmedi; gelecek iş. Erken durma, validation platosuna göre çalışıyor.

**T15. “Bu bir mühendislik projesi mi, araştırma mı?”**  
İkisi de: araştırma sorusu (IA³ vs AdaLoRA, EVA-02, fitoplankton) + tekrar üretilebilir mühendislik hattı (veri hazırlama, eğitim, değerlendirme, XAI, rapor/notebook). Yeni mimari değil; uygulama ve karşılaştırma katkısı.

**T16. “Gradient augmentation kullandınız mı?”**  
“Gradient augmentation” diye ayrı bir işlem yok; eğitim girdilerine online veri augmentasyonu (flip, 180° rotasyon, parlaklık/kontrast ±0,15) uyguladık. Bunu gradient'lere müdahale sanmayın; gradyan tarafında yalnızca gradient clipping 1,0 ve AMP GradScaler var.

**T17. “Katman bazında rank grafiğini gösterebilir misiniz?”**  
Bu koşular için gösteremeyiz; eğitim logu yalnızca epoch bazlı toplam rank ve min–max kaydetmiş. Katman bazlı geçmiş repoda yok, uydurmuyoruz. Gerçek epoch değerleri ve min/max slaytta mevcut; katman bazlı kayıt gelecek çalışmada eklenecek.

---

## 6. Tahtada anlatılacak üç şema

### 6.1 IA³ ölçekleme

```text
Giriş x ──► [Linear] ──► çıkış
             ▲
             │ ia3_l (1 × in_features)     ← feedforward modüllerde girişe
             │
Dikkat projeksiyonu: [Linear] ──► × ia3_l (out_features × 1)  ← çıkışa
```

Anlatım: “IA³ ağırlıkları değiştirmiyor; ara aktivasyonu öğrenilebilir bir ölçekle çarpıyor. Feedforward katmanlarında giriş, dikkat projeksiyonlarında çıkış ölçekleniyor. Bu yüzden parametre sayısı çok küçük.”

### 6.2 AdaLoRA rank bütçesi

```text
Rank toplamı
1008 ┤●──●──●        ●──●──●        ●──●──●
     │        ╲               ╲
 883 ┤         ● (epoch 4, min 3)
     │
 687 ┤                          ● (epoch 11, min 0)
     │
 672 ┤                                      ●──●──●──●  (epoch 17–20; min 0, max 12)
     └────────────────────────────────────────────────► epoch
     1  2  3  4  5 ... 10  11  12 ... 16  17  18  19  20
```

Anlatım: “Başlangıç toplamı 1008 (84×12), hedef 672 (84×8). Grafikteki 4. ve 11. epoch düşüşleri geçici maske durumları; son ince ayar fazı 4.208. adımda (epoch 17 başı) başlayınca rank 672'de oturuyor. Epoch bazında min 0, max 12; yani bazı katmanların ranki sıfırlanabiliyor. Katman bazlı geçmiş loglanmadığı için katman bazlı grafik yok.”

### 6.3 McNemar tablosu

```text
                    AdaLoRA doğru   AdaLoRA yanlış
IA³ doğru               1647              21
IA³ yanlış                56              76
```

Anlatım: “Discordant çiftler 21 ve 56. AdaLoRA, IA³'ün yanlış yaptığı 56 görüntüyü doğru yapıyor; IA³ ise AdaLoRA'nın yanlış yaptığı 21'ini. McNemar bu 56 vs 21 farkını test ediyor; p=0,000107.”

---

## 7. Son 10 dakika hızlı tekrar kartları

- Proje: 12 sınıf fitoplankton, EVA-02-Base, IA³ vs AdaLoRA, aynı split/seed.
- Veri: 12.000 → 8.400/1.800/1.800; 700/150/150; duplicate hash temizliği; grup metadata yok.
- Model: ViT-B/14, 224, 14 patch, 256+1 token, 12 blok, 768, 12 head, SwiGLU 2048, RoPE+abs, fc_norm+avg pool.
- Ön eğitim: ImageNet-22K MIM; EVA-CLIP öğretmeni; negatif kosinüs; etiketsiz.
- IA³: 79.872 adaptör + 9.228 head = 89.100; %0,1038; 17/20; 0,9257; 2.982 s; 5,365 GiB.
- AdaLoRA: 2.111.484; %2,4027; 23,7×; 20/20; 0,9457; 5.304 s; 3,108 GiB.
- AdaLoRA rank: 1008→672; tinit 526, tfinal 1.052; epoch 17; mask updates.
- Fark: +0,0201 (2,01 pp); GA [0,0098; 0,0297]; McNemar 15,013; p=0,000107.
- En zayıf: Leptocylindrus 0,8100/0,8702; dino30→Thalassiosira 16/15; Leptocylindrus→Rhizosolenia 14/8.
- Epoch rank: 1–3 1008; 4 883 (min 3); 5–10 1008; 11 687 (min 0); 12–16 1008; 17–20 672 (min 0, max 12). Katman bazlı log yok.
- Sınıf F1: en güçlü Thalassionema 0,9900/0,9967; en zayıf Leptocylindrus 0,8100/0,8702; hata 132/97.
- Sınırlılık: tek seed/split, küçük mirror, lisans, grup metadata yok, eşit olmayan bütçe, ImageNet vs CLIP norm, dış doğrulama yok, katman bazlı rank logu yok.
- Gelecek: IA³ 20 epoch; eşit parametre bütçesi; çoklu seed; tam WHOI/group split; dış doğrulama; CLIP norm; full FT/LoRA baseline; modül bazlı rank logu.
- Doğru dil: “Bu koşullarda AdaLoRA daha yüksek skor aldı”; “SOTA” deme; “nedensel üstünlük” deme; “test setiyle tuning” deme; “gradient augmentation” deme, “online veri augmentasyonu” de.
- Bootstrap: paired resampling, 1.000 örnek, seed 42, GA [0,0098; 0,0297]; kaynak Efron & Tibshirani (1993), Dietterich (1998); McNemar (1947).
- Grad-CAM: rapor/ek görsellerde; yerelleştirme ipucu, nedensellik değil.
- Ekip: Eyüp Cankat Sümer (model/PEFT), Salih Emre Kesici (veri/eğitim), Buse Gündüz (değerlendirme/XAI/istatistik), Yusuf Karaman (dokümantasyon/sunum/teslim).

---

## 8. Yasaklı ifadeler ve doğru alternatifleri

| Söyleme | Doğru söyle |
| :--- | :--- |
| “AdaLoRA IA³'ten kesin olarak üstün.” | “Bu split/bütçede AdaLoRA daha yüksek test macro-F1 aldı.” |
| “SOTA elde ettik.” | “12 sınıflı bu benchmark'ta güçlü bir PEFT karşılaştırması yaptık.” |
| “Test setiyle hiperparametre ayarladık.” | “Tüm seçimler validation macro-F1 ile yapıldı; test son değerlendirme.” |
| “Veri sızıntısı yok.” | “Birebir duplicate yok; grup metadata'sı olmadığı için ilişkili görüntü riski var.” |
| “Grad-CAM nedensellik kanıtlıyor.” | “Grad-CAM yerelleştirme ipucu; nedensellik kanıtı değil.” |
| “IA³ gereksiz.” | “IA³ 23,7× daha küçük bütçeyle güçlü bir verimlilik alternatifi.” |
| “Normalizasyon sorun değil.” | “ImageNet vs CLIP norm farkı bir sınırlılık; iç karşılaştırma geçerli, mutlak performans suboptimal olabilir.” |
| “20/20 erken durma yok.” | “AdaLoRA 20/20 tamamladı; logdaki flag patience'ın son epoch'ta dolmasından.” |
| “Tüm WHOI verisini kullandık.” | “12 sınıflı, 12.000 görüntülük dengeli alt kümeyi kullandık.” |
| “Model biyolojik olarak doğru özellikleri öğrendi.” | “Modelin duyarlı bölgelerini görselleştirdik; biyolojik doğrulama uzman işi.” |
| “Gradient augmentation uyguladık.” | “Eğitim girdilerine online veri augmentasyonu uyguladık; ayrı bir gradient augmentation işlemi yok.” |
| “Katman bazında rank dağılımını gösterdik.” | “Epoch bazlı toplam ve min–max gerçek; katman bazlı geçmiş loglanmadı.” |
| “768 boyut 768 katman demek.” | “Her token için 768 sayılık temsil vektörü; 12 blok var.” |
| “Bootstrap normal dağılım varsayar.” | “Paired bootstrap normallik varsayımı yapmaz; ampirik yeniden örnekleme kullanır.” |

---

## 9. Kısa terimler sözlüğü

| Terim | Kısa açıklama |
| :--- | :--- |
| PEFT | Parameter-efficient fine-tuning; omurgayı dondurup küçük adaptörleri eğitme |
| IA³ | Aktivasyonları öğrenilebilir ölçek vektörleriyle çarpma |
| AdaLoRA | LoRA + önem tabanlı dinamik rank bütçesi |
| LoRA | Düşük-rank A/B matrisleriyle ağırlık güncellemesi |
| Rank | Düşük-rank çarpımın etkin boyutu |
| MIM | Masked image modeling; maskelenen bölgelerin özelliklerini tahmin etme |
| EVA-CLIP | Görsel-metin kontrastif ön eğitimli öğretmen model |
| ViT | Vision Transformer |
| SwiGLU | Kapılı SiLU MLP varyantı |
| RoPE | Rotary position embedding; dönel konum gömme |
| Macro-F1 | Sınıf F1'lerinin eşit ağırlıklı ortalaması |
| Balanced accuracy | Sınıf recall'larının ortalaması |
| Cohen's kappa | Şans düzeltilmiş uyum |
| McNemar | Eşleştirilmiş ikili sonuçlar için test |
| Bootstrap | Yerine koyarak yeniden örnekleme ile GA tahmini |
| Grad-CAM | Gradyan tabanlı görsel yerelleştirme |
| AMP | Automatic mixed precision (FP16) |
| GMACs | Milyar çarpma-toplama işlemi |
| VRAM | GPU belleği |
| Early stopping | Validation iyileşmesi durunca eğitimi kesme |
| Gradient accumulation | Küçük mikro-batch gradyanlarını biriktirip tek optimizer adımı atma |
| Paired bootstrap | Aynı örnekler üzerinde eşleştirilmiş yerine koymalı yeniden örnekleme |
| Online veri augmentasyonu | Eğitim sırasında her örneğe dinamik uygulanan görüntü dönüşümleri (flip, rotasyon, parlaklık/kontrast) |
| Diklik düzenleyicisi | AdaLoRA'da PᵀP ve QᵀQ'yu birbirine yaklaştıran ‖PᵀP−QᵀQ‖_F² terimi |
| Önem skoru | AdaLoRA'da rank'lerin budanması için |λ|·(gradyan normları) ile hesaplanan skor |

---

## 10. Kaynaklar

- WHOI-Plankton: Sosik, H. M., WHOI. DOI `10.1575/1912/7341`.
- HF aynası: `https://huggingface.co/datasets/nf-whoi/whoi-plankton-small`.
- EVA-02: Fang et al., arXiv:2303.11331; *Image and Vision Computing* 149, 105171 (2024).
- EVA-CLIP: Sun et al., arXiv:2303.15389.
- IA³: Liu et al., NeurIPS 2022, arXiv:2205.05638.
- AdaLoRA: Zhang et al., ICLR 2023, arXiv:2303.10512.
- Bootstrap: Efron, B. & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.
- İstatistiksel testler: Dietterich, T. G. (1998). *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*. Neural Computation, 10(7), 1895–1923.
- McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages*. Psychometrika, 12(2), 153–157.
- timm model kartı: `https://huggingface.co/timm/eva02_base_patch14_224.mim_in22k`.
- Proje kodu: `src/models.py`, `src/data.py`, `src/evaluate.py`, `scripts/train.py`, `scripts/evaluate.py`.
- Rapor: `report/final_report.pdf`; sunum: `slides/proje_sunum.pptx`; notebook: `notebooks/final_results.ipynb`.

---

**Son not:** Sunumda emin olmadığın bir sayı sorulursa tahmin etme; “loglarda kontrol edip döneyim” de. Bu çalışma notundaki tüm sayılar `results/` altındaki gerçek çıktılardan alınmıştır.
