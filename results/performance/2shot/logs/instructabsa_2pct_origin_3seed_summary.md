# INSTRUCTABSA 2%-shot Origin 结果（3 seeds 平均）

论文 Table 2 (Res14, 2%-shot): Origin 63.36。
数据：`data/res/sample2_all.json`（49 条 gold，含 15 条无 aspect）。
超参：BS8 / LR1e-4 / 20ep / max_len108 / warmup0 / grad-clip1.0（与 MELM 组完全一致）。

| seed | best epoch | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 123 | 13 | 0.566248 | 0.641071 |
| 456 | 12 | 0.561485 | 0.640879 |
| 789 | 16 | 0.549498 | 0.615665 |
| **3-seed avg** | — | — | **0.632538** |
