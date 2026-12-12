# Pipeline validation artifacts (not final results)

These files prove that the data, training, checkpoint and resume paths work
end-to-end. They were produced with tiny balanced subsets so they run on a CPU.
**The metrics below are not final WHOI results and must not be reported as
model performance.**

## Environment

- Windows, CPU only (no CUDA)
- Python 3.10.11, torch 2.8.0+cpu, timm 1.0.31, peft 0.21.3
- Code: commit `3cd79e6ea38a875b136b602c22964aece41ca870`, working tree clean
  (`git_dirty=false` in every JSON log)
- `USE_TF=0` was set only because the local machine has an unrelated
  TensorFlow/OpenCV/NumPy import conflict; it does not affect the project code.
- Frozen split: `data/splits.csv`, SHA-256
  `501a5c304549ee6b5b3e2e9b81941c45732d093e572beb06a9ec85f11d1ee205`
  (LF normalized by `.gitattributes`).
- Dataset: `nf-whoi/whoi-plankton-small`, 12 classes.

## Dry-runs (1 epoch, batch size 1, 2 images per class)

```powershell
$env:USE_TF='0'
python scripts/train.py --method ia3 --epochs 1 --batch-size 1 --max-per-class 2 --output-dir results/dryrun
python scripts/train.py --method adalora --epochs 1 --batch-size 1 --max-per-class 2 --output-dir results/dryrun
python scripts/collect_results.py --results-dir results/dryrun
```

| Method | Trainable / total | Ratio | Train samples | Steps | Elapsed (s) | Val macro-F1 | Test macro-F1 | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| IA³ | 89.100 / 85.857.048 | %0.1038 | 24 | 24 | 290.1 | 0.0722 | 0.0152 | dry-run only |
| AdaLoRA | 2.111.484 / 87.879.516 | %2.4027 | 24 | 12 | 396.8 | 0.0333 | 0.0278 | dry-run only |

AdaLoRA finished at the target effective rank sum of 672
(`adalora_rank_schedule_reached_target=true`). The low scores are expected for
a one-epoch run on 24 images; they only show that the pipeline executes.

`results/validation/dryrun/tables/` is the output of `collect_results.py` for
these two runs. Missing values are shown as pending, not estimated.

## Resume test (AdaLoRA, 2 epochs, batch size 1, 1 image per class)

The output directory is kept outside the repository on purpose: the second
invocation would otherwise see the first invocation's untracked files and
record `git_dirty=true`.

```powershell
$env:USE_TF='0'
$out = Join-Path $env:TEMP 'whoi_resume_test'
python scripts/train.py --method adalora --epochs 2 --batch-size 1 --max-per-class 1 `
    --max-epochs-this-run 1 --output-dir $out
python scripts/train.py --method adalora --epochs 2 --batch-size 1 --max-per-class 1 `
    --max-epochs-this-run 1 --resume --output-dir $out
```

- First invocation: `status="incomplete"`, `run_completed=false`, 1/2 epochs,
  `global_step=6/12`, rank history `1008`.
- Resume invocation: `run_completed=true`, 2/2 epochs, `global_step=12/12`,
  rank history `1008 -> 672`, `adalora_rank_schedule_reached_target=true`,
  `skipped_optimizer_steps=0`, elapsed 313.7 s.
- Test macro-F1 after resume: 0.0583 on 12 test images (pipeline check only).

The resume test uses 6 optimizer steps per epoch and therefore reaches the
12-step AdaLoRA schedule exactly.

## CUDA resume fix (CPU integration evidence, commit `b730a36`)

The T4 run exposed `TypeError: RNG state must be a torch.ByteTensor` when
resuming a CUDA checkpoint: `torch.load(..., map_location=device)` moved the
CPU-side RNG states to the GPU. The fix loads resume state on CPU and coerces
every RNG state to a CPU `uint8` tensor; restored AdaLoRA allocator tensors are
moved to the model device.

This was verified with a 2-epoch IA³ run on 1 image per class, batch size 1,
outside the repository. After epoch 1 the checkpoint's `source_sha256` was
deliberately replaced with zeros to emulate resuming after a code-only fix:

- Without `--allow-source-mismatch`: the resume was rejected with
  `ValueError: Resume ayarları mevcut koşuyla eşleşmiyor` and exit code 1.
- With `--allow-source-mismatch`: resumed from epoch 1 to 2, `global_step`
  `12 -> 24/24`, `skipped_optimizer_steps=0`, `source_mismatch_allowed=true`,
  `commit=b730a36d638c72c8cc3b0b50b989abe49b61b06e`, `git_dirty=false`.
- Final tiny-subset scores (not model performance): test macro-F1 0.1296,
  accuracy 0.2500, 12 test images. Logs are in
  `results/validation/resume_fix/logs/`.

On this Windows checkout `data/splits.csv` has CRLF endings, so the local log
records `split_sha256=c05bdc90...`; the LF-normalized Git/Colab content is
`501a5c30...`. This is a local checkout artifact; the T4 run on Linux uses the
frozen LF hash.

## Tests

```powershell
$env:USE_TF='0'
python -m unittest discover -s tests -v
```

All 25 tests pass, including real IA³/AdaLoRA adapter save-load roundtrips,
letterbox aspect-ratio checks, `collect_results` status regressions, RNG-state
coercion on resume (including the CUDA restore branch without a GPU),
source-signature comparison and AdaLoRA allocator device placement.
