# Final experiment results

Numbers are collected from `results/logs/` and `results/metrics/`; missing runs are shown as pending, not estimated.

| Method | Trainable params | Trainable % | Epochs | Time (s) | Peak VRAM (GiB) | Val macro-F1 | Test macro-F1 | Balanced accuracy | Cohen's kappa | McNemar p | Status |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| IA3 | 89100 | 0.1038 | 17/20 (early stop) | 2982.3 | 5.3650 | 0.9288 | 0.9257 | 0.9267 | 0.9200 | 0.0001 | complete |
| ADALORA | 2111484 | 2.4027 | 20/20 (2 skipped steps) | 5304.4 | 3.1080 | 0.9493 | 0.9457 | 0.9461 | 0.9412 | 0.0001 | complete |

AdaLoRA minus IA³ test macro-F1 difference: 0.0201 (bootstrap 95% CI 0.0098 to 0.0297); McNemar p=0.000106774.

IA3 early stopped at epoch 17/20 after validation macro-F1 stopped improving; 1 optimizer step(s) skipped by AMP overflow.
ADALORA completed 20/20 epochs; 2 optimizer step(s) skipped by AMP overflow.
