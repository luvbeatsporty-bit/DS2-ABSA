# INSTRUCTABSA 2%-shot MELM（官方实现）结果（3 seeds 平均）

论文 Table 2 (Res14, 2%-shot): Origin 63.36, MELM 64.24。
数据：按论文 B.2 的 MELM 定义（标签线性化 + masked entity prediction）用官方代码复刻：
XLM-R base + `<B-POS>` 等标签 token 插在实体词两侧 + 双模型（entity/o）+ top-5 采样，
seeds 42-46 各生成一轮，产出 `all2_melmoff_key.json`（49 gold + 229 增强 = 278 条，负例 32.4%）。
此前 v2（219 条）/v3（229 条）为手写 BERT 版，非官方实现。
v2 3 seed 平均 0.6318、v3 0.6269；Origin 单 seed 0.6411。

| seed | best epoch | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 123 | 14 | 0.559541 | 0.666065 |
| 456 | 8 | 0.567143 | 0.641629 |
| 789 | 8 | 0.571429 | 0.660265 |
| **3-seed avg** | — | — | **0.655986** |
