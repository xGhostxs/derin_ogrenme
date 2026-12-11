# Colab/Kaggle'da tam eğitim (20 epoch)

Bu not, tam IA³ ve AdaLoRA koşularını oturum sınırı olan GPU ortamlarında
kaybetmeden çalıştırmak içindir. Küçük doğrulama koşuları `results/validation/`
altındadır; buradaki komutlar gerçek 8.400/1.800/1.800 split'ini kullanır.

Hazır notebook: `notebooks/t4_full_training.ipynb`. Notebook, aşağıdaki
komutları tek hücrede çalıştıran `scripts/run_t4_training.py` betiğini kullanır.

## 1. Colab hazırlığı

Runtime türünü **GPU** yapın. Drive'ı bağlayıp repoyu klonlayın:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
!git clone --branch cankat/fix-salih-pipeline \
    https://github.com/xGhostxs/derin_ogrenme.git /content/derin-ogrenme-proje
%cd /content/derin-ogrenme-proje
!pip -q install -r requirements.txt
```

PR birleştikten sonra `--branch cankat/fix-salih-pipeline` yerine `main`
kullanın.

Daha önce açılmış bir Colab klonunuz varsa notebook'u yeniden çalıştırmadan
önce kodu güncelleyin; aksi halde resume düzeltmesi uygulanmaz:

```bash
!git -C /content/derin-ogrenme-proje pull --ff-only
```

Bu güncelleme mevcut checkpoint'i silmez. Kod sürümü değiştiği için
`source_sha256` farklı görünür; aşağıdaki `--allow-source-mismatch` bayrağı
yalnızca bu farkı yok sayar. Split, config, seed, epoch, batch ve device
kontrolleri yine birebir yapılır.

Kalıcı çıktı klasörü:

```bash
export RESULTS=/content/drive/MyDrive/derin_ogrenme_proje/results
mkdir -p "$RESULTS"
```

GPU ve split'i doğrulayın:

```bash
python - <<'PY'
import hashlib, torch
from pathlib import Path
print('CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
p = Path('data/splits.csv')
print('split SHA-256:', hashlib.sha256(p.read_bytes()).hexdigest())
PY
```

Beklenen split hash'i:
`501a5c304549ee6b5b3e2e9b81941c45732d093e572beb06a9ec85f11d1ee205`.

## 2. IA³ (20 epoch, parçalı)

İlk çağrı yeni koşu başlatır; sonrakiler `--resume` ile devam eder. Her
parça en fazla 4 epoch çalışır, böylece Colab oturumu kopsa bile en fazla
bir parça tekrar edilir.

```bash
for i in 1 2 3 4 5; do
  if [ -f "$RESULTS/checkpoints/ia3_whoi/last/training_state.pt" ]; then
    EXTRA="--resume --allow-source-mismatch"
  else
    EXTRA=
  fi
  python scripts/train.py --method ia3 --max-epochs-this-run 4 \
      $EXTRA --output-dir "$RESULTS" || break
done
```

## 3. AdaLoRA (20 epoch, parçalı)

Aynı mantık; AdaLoRA'da rank schedule'ı 20 epoch'un toplam adımına göre
kurulur ve `--resume` rank allocator durumunu da geri yükler.

```bash
for i in 1 2 3 4 5; do
  if [ -f "$RESULTS/checkpoints/adalora_whoi/last/training_state.pt" ]; then
    EXTRA="--resume --allow-source-mismatch"
  else
    EXTRA=
  fi
  python scripts/train.py --method adalora --max-epochs-this-run 4 \
      $EXTRA --output-dir "$RESULTS" || break
done
```

## 4. Değerlendirme ve çıktılar

İki koşu `run_completed=true` olduktan sonra:

```bash
python scripts/evaluate.py --results-dir "$RESULTS"
python scripts/generate_gradcam.py --method ia3 --results-dir "$RESULTS"
python scripts/generate_gradcam.py --method adalora --results-dir "$RESULTS"
python scripts/collect_results.py --results-dir "$RESULTS"
```

Kontrol:

```bash
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['RESULTS'])
for method in ('ia3', 'adalora'):
    d = json.loads((root / 'logs' / f'{method}_whoi.json').read_text())
    print(method, 'completed=', d.get('run_completed'),
          'epochs=', d.get('epochs_completed'), '/', d.get('total_epochs'),
          'global_step=', d.get('global_step'), '/', d.get('total_step'))
print((root / 'tables' / 'final_results.md').read_text(encoding='utf-8'))
PY
```

`collect_results` eksik metriği tahmin etmez; iki test tahmini de yoksa
tablo `pending` kalır.

## 5. Kaggle notu

Kaggle'da çıktı klasörünü `/kaggle/working/results` yapın ve notebook'u
bitirmeden önce `results/logs`, `metrics`, `predictions`, `tables`,
`figures` klasörlerini indirilebilir çıktı olarak bırakın. 12 saatlik
oturumda 4 epoch'lık parçalar güvenli; oturum biterse aynı komutlarla
`--resume` kullanın. Drive kadar kalıcı olmadığı için her parça sonunda
çıktıları indirmek veya Kaggle dataset olarak kaydetmek gerekir.
