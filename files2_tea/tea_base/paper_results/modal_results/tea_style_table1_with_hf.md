# Table 1 (style). WRN-28-10, BatchNorm

Asterisk (*) in the prose caption denotes values transcribed from the original comparison table; HF-WS-TTA row uses your eval log for CIFAR-10(C) only when `--ours-log` is set. **Bold** = best among adaptation methods (excluding Source) per column. mCE for the HF-WS-TTA log block is **mean(100 − acc%)** over corruptions in the log (proxy; paper uses normalized mCE).

| Method | CIFAR-10(C) clean | CIFAR-10(C) sev5 Acc↑ | CIFAR-10(C) sev5 mCE↓ | CIFAR-10(C) sev1–5 Acc↑ | CIFAR-10(C) sev1–5 mCE↓ | CIFAR-100(C) clean | CIFAR-100(C) sev5 Acc↑ | CIFAR-100(C) sev5 mCE↓ | CIFAR-100(C) sev1–5 Acc↑ | CIFAR-100(C) sev1–5 mCE↓ | Tiny-ImageNet(C) clean | Tiny-ImageNet(C) sev5 Acc↑ | Tiny-ImageNet(C) sev5 mCE↓ | Tiny-ImageNet(C) sev1–5 Acc↑ | Tiny-ImageNet(C) sev1–5 mCE↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source* | 94.77 | 56.47 | 100.00 | 73.45 | 100.00 | 81.79 | 35.39 | 100.00 | 52.12 | 100.00 | 63.19 | 21.21 | 100.00 | 34.13 | 100.00 |
| Norm BN [52]* | 93.97 | 79.56 | 52.65 | 85.63 | 60.00 | 80.83 | 60.06 | 63.54 | 68.11 | 69.42 | 45.04 | 27.74 | 93.42 | 34.27 | 100.96 |
| DUA* [41]* | — | 80.10 | 50.78 | — | — | — | — | — | — | — | — | — | — | — | — |
| Pseudo PL [34]* | 93.75 | 51.42 | 106.98 | 72.62 | 99.37 | 80.52 | 53.40 | 72.12 | 64.53 | 75.29 | 47.84 | 28.26 | 91.22 | 39.83 | 91.67 |
| SHOT [36]* | 93.25 | 74.77 | 63.19 | 82.35 | 72.61 | 80.52 | 56.53 | 68.01 | 66.00 | 73.28 | 47.95 | 29.14 | 90.16 | **40.01** | **91.41** |
| TENT [60]* | 93.66 | 81.41 | 48.13 | 86.75 | 56.17 | 80.14 | 63.09 | 59.42 | 69.47 | 67.80 | 39.54 | 26.31 | 95.52 | 32.03 | 104.49 |
| ETA [45]* | 93.96 | 79.58 | 52.64 | 85.63 | 59.99 | 80.65 | 59.82 | 64.52 | 67.17 | 72.40 | 43.20 | 27.28 | 94.12 | 33.46 | 102.25 |
| EATA [45]* | 93.96 | 79.59 | 52.62 | 85.64 | 59.98 | 80.68 | 60.24 | 63.75 | 67.48 | 71.66 | 43.42 | 27.28 | 94.09 | 33.47 | 102.24 |
| SAR [46]* | 93.97 | 79.77 | 51.94 | 85.83 | 58.97 | 80.84 | 62.95 | 59.37 | 70.01 | 65.99 | 41.58 | 28.21 | 92.82 | 34.60 | 100.47 |
| TEA (Energy)* | **94.09** | **83.34** | 43.69 | **87.88** | 52.00 | **80.88** | **65.10** | **56.18** | **71.22** | **63.74** | **51.65** | **31.67** | **87.99** | 39.96 | 92.12 |
| HF-WS-TTA (this work) | 89.31 | 76.78 | **23.22** | 82.24 | **17.76** | — | — | — | — | — | — | — | — | — | — |
