# Test-Time Adaptation — Results Table
## ResNet-50 (BN) | Severity Level 5 | Metric: Accuracy (%)
## Format matches ReTTA Paper Table 1

Legend:
- `—` = fill from paper
- `RUN` = needs to be run
- Groups: **Noise** (Gauss/Shot/Impul) | **Blur** (Defoc/Glass/Motion/Zoom) | **Weather** (Snow/Frost/Fog/Brit) | **Digital** (Contr/Elastic/Pixel/JPEG)

---

## CIFAR-10-C

| Method            | Gauss. | Shot | Impul. | Defoc. | Glass | Motion | Zoom | Snow | Frost | Fog | Brit. | Contr. | Elastic | Pixel | JPEG | **Avg.** |
|-------------------|:------:|:----:|:------:|:------:|:-----:|:------:|:----:|:----:|:-----:|:---:|:-----:|:------:|:-------:|:-----:|:----:|:--------:|
| ResNet-50 (BN)    |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| TENT              |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| EATA              |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| SAR               |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| TEA               |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| MEMO              |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |
| DeYO              |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |
| AEA               |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |
| **ReTTA (ours)**  |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |

---

## CIFAR-100-C

| Method            | Gauss. | Shot | Impul. | Defoc. | Glass | Motion | Zoom | Snow | Frost | Fog | Brit. | Contr. | Elastic | Pixel | JPEG | **Avg.** |
|-------------------|:------:|:----:|:------:|:------:|:-----:|:------:|:----:|:----:|:-----:|:---:|:-----:|:------:|:-------:|:-----:|:----:|:--------:|
| ResNet-50 (BN)    |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| TENT              |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| EATA              |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| SAR               |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| TEA               |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| MEMO              |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |
| DeYO              |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |
| AEA               |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |
| **ReTTA (ours)**  |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |

---

## TinyImageNet-C

| Method            | Gauss. | Shot | Impul. | Defoc. | Glass | Motion | Zoom | Snow | Frost | Fog | Brit. | Contr. | Elastic | Pixel | JPEG | **Avg.** |
|-------------------|:------:|:----:|:------:|:------:|:-----:|:------:|:----:|:----:|:-----:|:---:|:-----:|:------:|:-------:|:-----:|:----:|:--------:|
| ResNet-50 (BN)    |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| TENT              |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| EATA              |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| SAR               |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| TEA               |   —    |  —   |   —    |   —    |   —   |   —    |  —   |  —   |   —   |  —  |   —   |   —    |    —    |   —   |  —   |    —     |
| MEMO              |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |
| DeYO              |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |
| AEA               |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |
| **ReTTA (ours)**  |  RUN   | RUN  |  RUN   |  RUN   |  RUN  |  RUN   | RUN  | RUN  |  RUN  | RUN |  RUN  |  RUN   |   RUN   |  RUN  | RUN  |   RUN    |

---

## Summary (Avg. Accuracy across all 15 corruptions)

| Method           | CIFAR-10-C | CIFAR-100-C | TinyImageNet-C |
|------------------|:----------:|:-----------:|:--------------:|
| ResNet-50 (BN)   |     —      |      —      |       —        |
| TENT             |     —      |      —      |       —        |
| EATA             |     —      |      —      |       —        |
| SAR              |     —      |      —      |       —        |
| TEA              |     —      |      —      |       —        |
| MEMO             |    RUN     |     RUN     |      RUN       |
| DeYO             |    RUN     |     RUN     |      RUN       |
| AEA              |    RUN     |     RUN     |      RUN       |
| **ReTTA (ours)** |    RUN     |     RUN     |      RUN       |
