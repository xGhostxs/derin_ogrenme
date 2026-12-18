# Sunum Konuşma Metni — 10 slayt (öğrenci diliyle)

> Yaklaşık **8–9 dakika** anlatım · slayt süreleri rehber niteliğinde
> Konuşmacılar: Yusuf (1, 2, 10), Salih (3, 4), Cankat (5, 6, 7), Buse (8, 9)

## 1. Başlık — 0:20 · Yusuf

Hocam merhaba, ben Yusuf. Biz bu projede mikroskop görüntülerinden 12 farklı fitoplankton sınıfını ayırt eden bir model yaptık. Hazır EVA-02 modelini iki farklı hafif eğitim yöntemiyle denedik: IA³ ve AdaLoRA. İkisini de aynı veride eğitip aynı test görüntülerinde karşılaştırdık. Arkadaşlarım sırayla anlatacak.

## 2. Motivasyon — 0:40 · Yusuf

Fitoplankton su kalitesini takip etmek için önemli. Aslında uzmanlar mikroskopta bunlara bakıp türünü belirliyor; ama bazı türler birbirine çok benziyor ve bu iş zaman alıyor. Biz de "acaba görüntüden otomatik sınıflandırma yapılabilir mi?" diye baktık. Modeli sıfırdan eğitmek pahalı olduğu için hazır modelin üstüne küçük ekler koyduk. Veri setimiz 12 sınıf ve 12 bin görüntü; test için 1.800 görüntü ayırdık. Baştan söyleyeyim, bu bir prototip; uzmanın yerine geçen bir sistem değil.

## 3. Veri: WHOI-Plankton aynası — 1:15 · Salih

Merhaba hocam, ben Salih. Veriyi WHOI-Plankton veri setinin Hugging Face'teki küçük bir kopyasından aldık. 12 sınıf seçtik, toplam 12 bin görüntü var. Önce tekrar eden ya da bozuk dosya var mı diye baktık; tekrar ya da bozuk örnek çıkmadı. Sonra her sınıfı kendi içinde %70 train, %15 validation, %15 test olarak böldük. Yani 8.400 eğitim, 1.800 doğrulama, 1.800 test görüntüsü var. Her sınıfta eşit sayı var: 700 train, 150 validation, 150 test. Bu yüzden ayrıca sınıf dengeleme yapmamız gerekmedi. İki sınırlılık var: birincisi, veri lisansı ve erişim konusunu orijinal WHOI verisiyle ayrıca kontrol etmek lazım. İkincisi, hangi görüntünün hangi cruise ya da gruba ait olduğu bilgisi yok. Yani aynı çekimden görüntüler train ve test arasında dağılmış olabilir; bunu engelleyemedik, sınırlılık olarak yazdık.

## 4. Veri hattı ve eğitim protokolü — 1:15 · Salih

Görüntüleri önce griyse 3 kanala çeviriyoruz. Sonra oranını bozmadan 224×224'e getiriyoruz, yani letterbox yapıyoruz. Eğitimde ayrıca yatay ve dikey çevirme, 180 derece döndürme, hafif parlaklık ve kontrast ekliyoruz. Validation ve testte sadece boyutlandırma ve normalizasyon var. İki yöntemde de aynı seed ve aynı split kullanıldı; AdamW, cosine decay, %5 warmup ve 0,1 label smoothing var. En iyi modeli validation macro-F1'ine göre seçtik, testi sona sakladık. Batch ayarları şöyle: IA³'te 32, AdaLoRA'da 16 ve 2 adım birikim var; ikisinde de etkin batch 32 oluyor ve epoch başına 263 adım var. Toplam plan 20 epoch, yani 5.260 adım. AMP bazen taşıyor; o adımı atlıyoruz. IA³'te 1, AdaLoRA'da 2 adım atlandı. Bir de şunu belirteyim: normalizasyonda ImageNet değerlerini kullandık, EVA-02 normalde CLIP değerleriyle çalışıyor. Bunu sonradan fark ettik; yeniden eğitmedik, rapora sınırlılık olarak ekledik.

## 5. EVA-02: MIM ön eğitimli güçlü omurga — 1:00 · Cankat

Ben Cankat. Kullandığımız model EVA-02-Base. Aslında bu bir ViT modeli: 224×224 görüntüyü 14×14'lük parçalara bölüyor, 12 bloğu ve 768 boyutlu gizli katmanları var. ImageNet-22K verisinde etiketsiz MIM ile eğitilmiş; yani görüntünün maskelenen parçalarını, EVA-CLIP öğretmeninin çıkarımlarına benzeyecek şekilde tahmin etmeyi öğrenmiş. Biz bu büyük modelin ağırlıklarını dondurduk. Üstüne 12 sınıf için yeni bir çıkış katmanı ve seçtiğimiz adaptör katmanlarını ekledik; sadece onları eğittik. Slaytta modelin parametre sayısı 85,8 milyon yazıyor; 23,2 GMACs da işlem maliyeti. Bir de not: buradaki G1 smoke testi sadece kod çalışıyor mu diye yaptığımız test, sonuç değil.

## 6. IA³: %0,10 bütçeyle 0,9257 — 1:05 · Cankat

IA³ aslında basit bir yöntem. Modelin kendi ağırlıklarını değiştirmiyoruz; katmanların çıktısına küçük bir ölçek vektörü ekleyip çarpıyoruz. Her blokta 7 katman seçtik: dikkatte q, k, v ve proj; MLP'de de `fc1_g`, `fc1_x` ve `fc2`. 12 blokta 84 katman ediyor. Adaptörler 79.872 parametre, yeni sınıflandırıcı 9.228 parametre; toplam 89.100 eğitilebilir parametre. Bu da modelin yaklaşık yüzde 0,1'i. T4'te eğitim 49 dakika sürdü. Validation en iyi skorunu epoch 13'te 0,9288 ile aldı; sonra 4 epoch daha iyileşme olmayınca epoch 17'de durdu. Test macro-F1'i 0,9257.

## 7. AdaLoRA: rank bütçesini eğitimde dağıtır — 1:05 · Cankat

AdaLoRA da aynı 84 katmanı kullanıyor. Farkı, düşük-rank güncellemenin boyutunu eğitim sırasında değiştirmesi. Başlangıç rankı 12, hedef 8; toplamda 1008 rank varken 672'ye iniyor. 5.260 adımın ilk 526'sı ısınma, son 1.052'si ince ayar; arada hangi katmana ne kadar rank verileceğine önemine göre karar veriyor. Grafikte 4. ve 11. epoch'taki düşüşler geçici; 17. epoch'ta 672'de sabitleniyor. Bu modelde 2.111.484 eğitilebilir parametre var, yani yüzde 2,4; IA³'ün 23,7 katı. Eğitim 88 dakika sürdü, 20 epoch'un tamamı bitti. Test macro-F1'i 0,9457. Logda `early_stopped` yazıyor ama burada gerçekten erken durmadı; son epoch'ta sabır değeri dolduğu için öyle görünüyor.

## 8. Sonuçlar: +2,01 pp, ama 23,7× parametre — 1:15 · Buse

Ben Buse. Aynı 1.800 test görüntüsünde IA³ 0,9257, AdaLoRA 0,9457 macro-F1 aldı. Yani AdaLoRA 2,01 puan önde. Bu fark gerçekten anlamlı mı diye baktık: aynı görüntüler üzerinde bootstrap yaptık, güven aralığı 0,0098–0,0297 çıktı, yani sıfırı içermiyor. McNemar testinde de p değeri 0,000107. Yani bu test setinde fark tesadüf gibi görünmüyor. Ama şunu da söylemem lazım: AdaLoRA 23,7 kat daha fazla parametre ve 1,78 kat daha uzun eğitim kullanıyor. Ayrıca IA³ 17. epoch'ta durdu, AdaLoRA 20 epoch'u bitirdi; öğrenme oranları da farklı. Yani tam eşit bütçeli bir karşılaştırma değil. Yine de IA³'ün çok daha az parametreyle 0,9257'ye çıkması bence önemli.

## 9. Grad-CAM ve hata analizi — 1:15 · Buse

Modele nereye baktığını görmek için Grad-CAM çıkardık. Buradaki görseller doğru ve yanlış örnekler; kırmızı bölgeler modelin daha çok baktığı yerler. Ama bu sadece ipucu; modelin gerçekten biyolojik olarak doğru yere baktığının kanıtı değil. Hata analizine bakınca iki modelde de en zayıf sınıf `Leptocylindrus`: IA³'te 0,81, AdaLoRA'da 0,87. En çok karışan çift `dino30` ile `Thalassiosira`: IA³'te 16, AdaLoRA'da 15 kez. Bir de `Leptocylindrus`, `Rhizosolenia`, `Cerataulina` ve `Guinardia delicatula` ile karışıyor; bunların görüntüleri gerçekten benziyor. AdaLoRA özellikle `Leptocylindrus` sınıfında daha iyi. Detaylı tablolar ve hata galerisi `results` klasöründe var.

## 10. Sonuç ve gelecek iş — 0:40 · Yusuf

Toparlarsak: AdaLoRA testte 2 puan daha yüksek, ama 23,7 kat daha fazla parametre ve 1,78 kat daha uzun eğitimle. IA³ ise çok küçük bir bütçeyle 0,9257'ye ulaşıyor; asıl ilginç sonuç bence bu. Sınırlılıklarımız tek seed, küçük veri, grup bilgisi olmaması, bütçelerin eşit olmaması ve normalizasyon farkı. Gelecekte IA³'ü de 20 epoch'a tamamlayıp bütçeleri eşitleyerek tekrar karşılaştırmak isteriz. Teşekkürler hocam, sorularınızı alabiliriz.
