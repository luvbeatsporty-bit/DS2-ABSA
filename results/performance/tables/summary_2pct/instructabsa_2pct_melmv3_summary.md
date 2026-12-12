# INSTRUCTABSA 2%-shot MELM v3 结果（3 seeds 平均）

论文 Table 2 (Res14, 2%-shot): Origin 63.36, MELM 64.24。
数据：`scripts/make_melmfix_v3b.py` 生成的 `all2_melmv3_key.json`（229 条）。
相较 v2（219 条、负例仅 6.8%、8 条重复 aspect、部分极性错配）：
v3 负例同样复制 5 份（负例占 39.3%，接近官方 5% MELM 的 39.2%），
按 aspect 轮转做多实体替换、候选词排除句内词与反向极性词、替换后校验 span 与重复 aspect。
上一版（melmfix/v2）3 seed 平均：0.6318；Origin 单 seed：0.6411。

| seed | best epoch | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 123 | 9 | 0.547670 | 0.607029 |
| 456 | 3 | 0.569517 | 0.648674 |
| 789 | 4 | 0.567096 | 0.625121 |
| **3-seed avg** | — | — | **0.626941** |
