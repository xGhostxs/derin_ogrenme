# Derin Öğrenme Projesi — EVA-02 + IA³ / AdaLoRA

Fitoplankton tür sınıflandırması için EVA-02-Base üzerinde iki PEFT yönteminin
(IA³ ve AdaLoRA) karşılaştırılması.

> Gerçek T4 koşuları tamamlandı. AdaLoRA 20/20 epoch; IA³ 17/20'de early
> stopping (patience 4). Nihai sonuçlar `report/final_report.md`,
> `slides/proje_sunum.md` ve `results/tables/final_results.md` içindedir.
> Teslim dosyaları: `report/final_report.pdf`, `slides/proje_sunum.pptx` ve
> çıktıları gömülü `notebooks/final_results.ipynb`. Hiçbir deney metriği
> tahmin edilmemiştir.

## Ekip

| Üye | Görev |
| :--- | :--- |
| Eyüp Cankat Sümer | Model & PEFT + teknik entegrasyon |
| Salih Emre Kesici | Veri & eğitim döngüsü |
| Buse Gündüz | Değerlendirme, XAI & istatistik |
| Yusuf Karaman | Dokümantasyon, sunum & teslim |

## Teslim dosyaları

| Dosya | İçerik |
| :--- | :--- |
| [`report/final_report.pdf`](report/final_report.pdf) | 14 sayfa, A4; kapak, 5 tablo, 11 figür altyazısı, yer imleri ve sayfa numaraları |
| [`slides/proje_sunum.pptx`](slides/proje_sunum.pptx) | 10 slayt, 16:9; konuşmacı notları, alt metinli figürler ve düzenlenebilir tablolar |
| [`notebooks/final_results.ipynb`](notebooks/final_results.ipynb) | Çıktıları gömülü nihai sonuç notebook'u; mevcut `results/` dosyalarını okur, yeniden eğitim gerektirmez |

Markdown kaynakları: `report/final_report.md`, `slides/proje_sunum.md`.
Teslim dosyalarını yeniden üretmek için (Windows + Word/PowerPoint COM):

```powershell
pip install -r requirements-deliverables.txt
python scripts\build_report_pdf.py
python scripts\build_slides.py
```

## Klasör yapısı

```text
src/models.py                     # EVA-02 + IA³ / AdaLoRA fabrikası (Cankat)
src/data.py                       # WHOI dataset, transforms ve frozen split yükleyici
src/evaluate.py                   # Metrikler ve paired istatistik
src/xai.py                        # Grad-CAM yardımcıları
scripts/inspect_modules.py        # hedef modül isimlerini doğrular
scripts/smoke_test.py             # G1: dataset olmadan forward/backward testi
scripts/train.py                  # Gerçek WHOI eğitim koşusu
scripts/evaluate.py               # Test metrics, confusion ve paired testler
scripts/generate_gradcam.py       # Grad-CAM galerisi
scripts/plot_adalora_rank.py      # AdaLoRA rank bütçesi grafiği
scripts/generate_error_gallery.py # Yanlış sınıflandırılan görüntü galerisi
scripts/build_report_pdf.py       # Markdown → DOCX → PDF rapor üretimi
scripts/build_slides.py           # 10 slaytlık PPTX üretimi
notebooks/                        # Pipeline ve çıktıları gömülü nihai sonuç notebook'u
notebooks/final_results.ipynb     # Nihai tablo, figür ve istatistikler (mevcut results/ dosyalarından)
configs/                          # IA³ ve AdaLoRA hiperparametreleri
docs/                             # ekip içi entegrasyon ve devir notları
results/                          # JSON, figür, checkpoint (checkpoint'ler git dışı)
report/final_report.md            # Gerçek koşu sonuçlarıyla nihai rapor
report/final_report.pdf           # Teslim PDF raporu (14 sayfa)
slides/proje_sunum.md             # 10 dakikalık konuşma/slayt taslağı
slides/proje_sunum.pptx           # Teslim sunumu (10 slayt, 16:9)
```

## Hızlı başlangıç (Colab)

1. Bu klasörü GitHub'a push edin (public repo Colab'da en kolayıdır; private
   repo için token veya Drive'a yükleme gerekir).
2. Colab'da yeni notebook açın; runtime türünü **GPU** yapın.
3. Repoyu klonlayın:

```bash
!git clone https://github.com/xGhostxs/derin_ogrenme.git /content/derin-ogrenme-proje
%cd /content/derin-ogrenme-proje
```

4. Bağımlılıkları kurun (torch/torchvision Colab'da hazır):

```bash
!pip -q install -r requirements.txt
```

5. Hedef modülleri doğrulayın:

```bash
!python scripts/inspect_modules.py
```

6. G1 smoke testini çalıştırın:

```bash
!python scripts/smoke_test.py --method both \
    --output-dir /content/drive/MyDrive/derin_ogrenme_proje/results
```

Colab free oturumları kopabilir; JSON ve checkpoint'leri mutlaka Drive'a yazın.

## Yerel kurulum (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision
pip install -r requirements.txt
python scripts/inspect_modules.py
python scripts/smoke_test.py --method both --no-pretrained --steps 2
```

`--no-pretrained --steps 2` hızlı yapı testidir; gerçek G1 testi için
`--pretrained` ve AdaLoRA için `--steps 20` kullanın. Yerel ortamda
Transformers'ın TensorFlow/OpenCV algılaması NumPy ile çakışırsa eğitim
komutundan önce `$env:USE_TF='0'` ayarlayın.

## G1 kabul kriteri

- [x] IA³ ve AdaLoRA modelleri kuruluyor.
- [x] Dummy `[2, 3, 224, 224]` girişte çıkış `[2, 12]`, loss sonlu.
- [x] `head` eğitilebilir; parametre oranı kayıtlı.
- [x] AdaLoRA etkin rankı (sıfır olmayan `lora_E`) mask adımlarında değişiyor; `tfinal` sonrası hedef bütçede sabitleniyor.
- [x] Adapter save/load sonrası logitler `allclose`.
- [x] `results/g1_smoke_test.json` üretildi.

## Tam eğitim sonuçları (T4)

Gerçek WHOI koşuları tamamlandı; tüm sayılar `results/logs/`,
`results/metrics/` ve `results/predictions/` altındaki çıktılardan alınmıştır.
Ayrıntılı rapor: `report/final_report.pdf` / `report/final_report.md`;
sunum: `slides/proje_sunum.pptx` / `slides/proje_sunum.md`.

| Yöntem | Epoch | Eğitilebilir param. | Val macro-F1 | Test macro-F1 | Balanced acc. | Kappa | Süre | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IA³ | 17/20 (early stop) | 89.100 | 0,9288 | 0,9257 | 0,9267 | 0,9200 | 2.982,3 s | 5,365 GiB |
| AdaLoRA | 20/20 | 2.111.484 | 0,9493 | **0,9457** | **0,9461** | **0,9412** | 5.304,4 s | 3,108 GiB |

- AdaLoRA − IA³ test macro-F1 farkı: **+0,0201** (2,01 pp); bootstrap %95 GA
  **[0,0098; 0,0297]**, McNemar **p = 0,000107**.
- IA³ validation macro-F1 epoch 13'ten sonra iyileşmediği için 17/20'de early
  stopping ile durdu; AdaLoRA 20/20 tamamladı. Karşılaştırma eşit epoch veya
  eşit parametre bütçeli değildir.
- Test kümesi 1.800 görüntüdür; tahminlerin tamamı `data/splits.csv` içindeki
  `split=test` satırlarıyla eşleşir, train/validation ile çakışma yoktur.
- Özet tablo: `results/tables/final_results.md`; istatistik:
  `results/metrics/statistical_tests.json`.
- Rank ve hata galerisi figürleri: `results/figures/adalora_rank_budget.png`,
  `results/figures/error_gallery_ia3.png`,
  `results/figures/error_gallery_adalora.png`.

## Veri, eğitim ve değerlendirme

İlk çalıştırmada veriyi indirip sınıfları hash ile tekilleştirin. Betik
`data/manifest.csv`, seed 42 ile dondurulmuş `data/splits.csv`,
`data/class_names.json`, EDA özeti ve dağılım/görüntü özellik grafikleri üretir:

```powershell
python scripts\prepare_whoi_data.py
```

Hariç tutulan genel/karışık etiketler çıkarıldıktan sonra mirror'daki en sık
görülen 12 sınıf seçilir. Mirror sınıf başına en fazla 1.000 görüntü içerdiği
için bu seçimde 12 sınıfın her birinde 1.000 görüntü vardır. Bu dengeli alt
kümede sınıf dengesizliği sampler ile giderilmez: eğitim her epoch'ta
`shuffle=True` kullanır, loss sınıf ağırlığı içermez.

Train / validation / test görüntüleri sınıf bazında %70 / %15 / %15 ayrılır.
Tekrarlanan görüntüler bölünmeden önce çıkarılır. Mirror cruise/grup
metadata'sı sunmadığından group split yapılamaz; birebir olmayan ilişkili
görüntülerin farklı bölümlere düşmesi olası bir sınırlılıktır.
EDA; boyut, PIL görüntü modu, gri-ton parlaklık/kontrast dağılımları ve aynı
pixel hash'inin farklı etiketlerle görünmesi kontrollerini içerir. Hash
çakışması kontrolü tüm olası etiket gürültüsünü tespit etmez; görsel uzman
incelemesinin yerini tutmaz. Tüm görüntüler en-boy oranı korunarak letterbox
ile 224×224'e getirilir: uzun kenar 224 piksele ölçeklenir, kısa kenar siyah
dolgu ile tamamlanır ve hiçbir kenar kırpılmaz. Eğitimde letterbox sonrası
çevirme, 180° döndürme ve hafif parlaklık/kontrast augmentasyonu uygulanır;
validation/test yalnızca letterbox ve normalizasyon kullanır.

Hazırlanan seed-42 split: **8.400 / 1.800 / 1.800** görüntü, 12 sınıfın
her birinde **700 / 150 / 150**. Manifest taramasında 12.000 seçili görüntüde
duplicate veya bozuk örnek bulunmadı. `data/splits.csv` SHA-256:
`501a5c304549ee6b5b3e2e9b81941c45732d093e572beb06a9ec85f11d1ee205`
(LF satır sonları; `.gitattributes` ile sabitlenir).

Önce gerçek verili kısa uçtan uca doğrulama (AdaLoRA'da en az 10 optimizer
adımı; bu ayar sınıf başına en fazla 2 görüntü ve batch size 1 kullanır):

```powershell
python scripts\train.py --method ia3 --epochs 1 --batch-size 1 --max-per-class 2 --output-dir results/dryrun
python scripts\train.py --method adalora --epochs 1 --batch-size 1 --max-per-class 2 --output-dir results/dryrun
```

CPU'da yapılan son doğrulama koşularının küçük log/metric kopyaları
`results/validation/` altında tutulur. Bunlar performans sonucu değildir;
yalnızca veri, checkpoint ve resume hattının çalıştığını gösterir. Nihai T4
koşularının gerçek log/metrikleri `results/logs/` ve `results/metrics/`
altındadır; `results/validation/` yalnızca altyapı doğrulamasıdır.

Tam eğitim için `--max-per-class` seçeneğini kaldırın. Model configleri
`configs/ia3.yaml` ve `configs/adalora.yaml` içindedir; çalıştırmaların ikisi
de aynı `data/splits.csv` kullanmalıdır:

```powershell
python scripts\train.py --method ia3 --output-dir results
python scripts\train.py --method adalora --output-dir results
python scripts\train.py --method ia3 --resume --output-dir results
```

Oturum süre sınırı olan ortamlarda tam schedule'ı koruyarak epoch bazında
parçalı çalıştırma ve sürdürme mümkündür:

```powershell
python scripts\train.py --method adalora --max-epochs-this-run 2 --output-dir results
python scripts\train.py --method adalora --max-epochs-this-run 2 --resume --output-dir results
```

Resume; yöntem, config, seed, split hash'i, batch/accumulation, toplam epoch,
pretrained seçimi, device türü ve eğitim kaynak kodu hash'i aynı olduğunda
kabul edilir. Yalnızca kod sürümü değiştiyse (örneğin bir resume hatası
düzeltildikten sonra) `--allow-source-mismatch` eklenir; bu bayrak yalnızca
kaynak kodu hash'ini yok sayar, diğer tüm alanlar yine birebir eşleşmelidir.
AdaLoRA rank maskesi ve önem/belirsizlik birikimleri,
optimizer/scheduler ve RNG durumları checkpoint'e yazılır. Geçen süre ve
gözlenen en yüksek VRAM de oturumlar arasında biriktirilir. AdaLoRA'da early
stopping, rank bütçesi final ayırma eşiğine gelene kadar uygulanmaz. AMP
overflow nedeniyle atlanan optimizer adımında scheduler ve AdaLoRA rank
allocator ilerletilmez; koşu durdurulmadan atlanan adım sayısı kaydedilir.

Eğitim en iyi validation macro-F1 checkpoint'ini ve son epoch resume durumunu
kaydeder. JSON/CSV logları `results/logs/`, checkpoint'ler
`results/checkpoints/`, test tahminleri `results/predictions/` altındadır.
`results/logs/` sürüm kontrolüne dahildir; gerçek koşu kayıtları repoda
tutulur. İki koşu tamamlandıktan sonra:

```powershell
python scripts\evaluate.py
python scripts\generate_gradcam.py --method ia3
python scripts\generate_gradcam.py --method adalora
python scripts\collect_results.py
```

Metrikler, sınıf raporları, normalize karmaşıklık matrisleri, McNemar testi,
bootstrap macro-F1 farkı güven aralığı ve Grad-CAM galerileri üretilir.
`results/tables/final_results.md` gerçek log/metric dosyalarından toplanır;
eksik koşular tahmin edilmez.

**Donanım notu:** EVA-02 büyük bir modeldir. Nihai T4 koşuları tamamlandı
(AdaLoRA 20/20; IA³ 17/20 early stop) ve çıktılar `results/` altına işlendi.
Yeni veya uzun koşular için Colab/Kaggle GPU kullanın ve `--output-dir` ile
çıktı klasörünü kalıcı diske yönlendirin. Hazır T4 notebook'u:
`notebooks/t4_full_training.ipynb`; adım adım 20 epoch'luk parçalı akış:
`docs/colab_full_training.md`. `--resume` aynı split, config ve toplam epoch
sayısıyla kullanılmalıdır.

## G1 ölçümleri (Colab T4 GPU, 24 Kasım 2026)

**Ortam:** Tesla T4, Python 3.13.16, torch 2.14.1+cu130, timm 1.0.31,
peft 0.21.3.

| Yöntem | Eğitilebilir / Toplam | Oran | Round-trip | Not |
| :--- | ---: | ---: | :---: | :--- |
| IA³ | 89.100 / 85.857.048 | %0.1038 | ✅ | 2 adım, loss 1.5033 |
| AdaLoRA | 2.111.484 / 87.879.516 | %2.4027 | ✅ | 20 adım, loss 0.0590; etkin rank 1008 → 672 |

- `results/g1_smoke_test.json` Colab T4 GPU'da, pretrained ağırlıklarla
  üretildi; iki yöntemde de çıkış `[2, 12]`, loss sonlu ve
  `roundtrip_ok=True`.
- AdaLoRA 20 adımlık smoke testinde `tinit=2`, `tfinal=4`, `deltaT=10`.
  Etkin rank 16. adımda hedef bütçeye (84 katmanda toplam 672) iniyor ve
  orada sabitleniyor; `rank_budget_ok=True`. Maskeler arasında tripletler
  yeniden aktifleşebildiği için ara adımlarda (10 → 11) geçici artış
  görülebilir.
- Ayrıntılı ortam ve run log: `results/g1_colab_run.md`.
- Salih'in eğitim döngüsü için entegrasyon sözleşmesi: `docs/handoff_salih.md`.

## Notlar

- `task_type=None` kullanılıyor; timm modelleri Hugging Face transformer değildir.
- `modules_to_save=["head"]` olmadan 12 sınıflı baş öğrenmez.
- AdaLoRA'da `total_step` gerçek eğitim adım sayısıyla eşleşmeli ve eğitim
  döngüsünde `model.base_model.update_and_allocate(step)` çağrılmalı.
- AdaLoRA'da `SVDLinear.ranknum` `init_r` değerinde kalır; etkin rank
  `lora_E` içindeki sıfır olmayan girdilerle ölçülür. Maskeler arasında
  sıfırlanan tripletler yeniden aktifleşebilir; `tfinal` sonrasında mask her
  adımda uygulanır.
