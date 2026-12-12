# TAG-BERT 2%-shot 修正后结果（3 seeds 平均）

论文 Table 2 (Res14, 2%-shot): Origin 37.49, MELM 46.26。
修正点：Table 7 的 5e-6 属标签精修配置；baseline 用 LR 5e-5；gold seed 只保留有 aspect 的样本。

| 方法 | seed | best epoch | Val F1 | Test F1 |
|---|---:|---:|---:|---:|
| origin | 123 | 19 | 0.318344 | 0.398573 |
| origin | 456 | 19 | 0.327913 | 0.403419 |
| origin | 789 | 13 | 0.328255 | 0.388792 |
| **origin** | 3-seed avg | — | — | **0.396928** |
| melm | 123 | 8 | 0.361246 | 0.453950 |
| melm | 456 | 6 | 0.358034 | 0.442804 |
| melm | 789 | 12 | 0.342667 | 0.435745 |
| **melm** | 3-seed avg | — | — | **0.444166** |
