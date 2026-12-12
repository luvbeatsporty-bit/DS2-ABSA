# Table 5 复现结果（DS²-ABSA(Para), 5%-shot）

- 数据来源：`logs/table5/alignment_metrics.jsonl`
- Senti 口径：仅统计边界被成功召回的 aspect 的 3 类 macro-F1（论文 Table 5 的条件口径，缺失 aspect 不计入）

| Method | Lap14 Asp | Lap14 Senti | Lap14 Pair | Res14 Asp | Res14 Senti | Res14 Pair |
|---|---:|---:|---:|---:|---:|---:|
| Key-point-driven | 59.57 | 60.77 | 46.10 | 62.48 | 63.88 | 53.90 |
|   w/ label refinement | 68.02 | 66.29 | 56.60 | 69.62 | 71.34 | 65.19 |
| Instance-driven | 69.30 | 79.84 | 58.14 | 81.39 | 86.53 | 75.39 |
|   w/ label refinement | 77.00 | 82.09 | 65.60 | 88.25 | 90.55 | 83.92 |

## 与论文的差值（本机 − 论文）

| Method | Lap14 Asp | Lap14 Senti | Lap14 Pair | Res14 Asp | Res14 Senti | Res14 Pair |
|---|---:|---:|---:|---:|---:|---:|
| Key-point-driven | -0.51 | -3.37 | -3.50 | +5.16 | -7.54 | +3.38 |
|   w/ label refinement | -0.66 | -3.35 | -6.41 | +1.63 | -10.51 | +0.25 |
| Instance-driven | -1.60 | -0.33 | -2.27 | +3.67 | +0.41 | +3.46 |
|   w/ label refinement | -9.26 | -3.78 | -11.33 | +0.09 | +2.29 | +1.21 |

## 论文的三条论断是否成立

- 精炼前 ins − key 的 Pair 差（论文 15.61）：+12.04 / +21.48  → 均值 +16.76
- key 流精炼带来的 Pair 提升（论文称 >10）：+10.50 / +11.28
- ins 流精炼带来的 Pair 提升（论文称 >10）：+7.46 / +8.53
- 精炼带来的 Asp F1 提升（均值）：+7.54（4 格）
