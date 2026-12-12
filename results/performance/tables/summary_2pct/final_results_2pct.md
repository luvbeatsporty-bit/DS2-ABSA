# 2%-shot 实验结果汇总（Res14，5 折验证口径不变）

生成时间：2026-11-23T22:56:02

| Backbone | 方法 | Best epoch | Val F1 | Test F1 | 配置 |
|---|---|---:|---:|---:|---|
| TAG-BERT | Origin | 1 | 0.006599 | 0.007800 | gold 49, BS8 LR5e-6 20ep |
| TAG-BERT | MELM | 20 | 0.280186 | 0.339820 | MELM 294, BS8 LR5e-6 20ep |
| TAG-BERT | DS²-ABSA | 7 | 0.533632 | 0.577919 | 5ep BS32 LR3e-6 → gold 20ep BS8 LR5e-6 ×2 |
| PARAPHRASE | Origin | 14 | 0.435352 | 0.547536 | gold 49, BS8 LR1e-4 20ep |
| PARAPHRASE | MELM | 7 | 0.457600 | 0.508238 | MELM 294, BS8 LR1e-4 20ep |
| PARAPHRASE | DS²-ABSA | 9 | 0.571633 | 0.634720 | 5ep BS32 LR3e-5 → gold 20ep BS8 LR1e-4 |
| INSTRUCTABSA | Origin | 13 | 0.566248 | 0.641071 | gold 49, BS8 LR1e-4 20ep |
| INSTRUCTABSA | MELM | 4 | 0.523741 | 0.595315 | MELM 294, BS8 LR1e-4 20ep |
| INSTRUCTABSA | DS²-ABSA | 8 | 0.619335 | 0.694030 | 5ep effBS24 LR2e-5 → gold 20ep BS8 LR1e-4 |

## 逐阶段（DS²-ABSA）

### TAG-BERT

| 指标文件 | 轮数 | Best Val F1 | 对应 Test F1 |
|---|---:|---:|---:|
| tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter0_seed123.jsonl | 5 | 0.535817 | 0.595291 |
| tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter0_seed123.jsonl | 20 | 0.539896 | 0.593835 |
| tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl | 5 | 0.531538 | 0.579521 |
| tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl | 20 | 0.533632 | 0.577919 |

### PARAPHRASE

| 指标文件 | 轮数 | Best Val F1 | 对应 Test F1 |
|---|---:|---:|---:|
| paraphrase_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl | 5 | 0.533582 | 0.606387 |
| paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl | 20 | 0.571633 | 0.634720 |

### INSTRUCTABSA

| 指标文件 | 轮数 | Best Val F1 | 对应 Test F1 |
|---|---:|---:|---:|
| instructabsa_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl | 5 | 0.613256 | 0.681985 |
| instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl | 20 | 0.619335 | 0.694030 |

## 数据说明

- 2% gold：data/res/sample2_all.json（49 条）。
- 2% MELM：scripts/make_melm_2pct.py 从 49 条 gold 句用 BERT-MLM 生成 245 条替换句 + 49 原句 = 294 条；
  5% MELM 数据并非 2% 的子集，故不能直接抽样。
- 2% DS² 合成数据：data_synthetic_norm/res/all2_gpt-3.5-turbo-0125_{key,ins}.json。
- 交付路径：逐轮指标 outputs/metrics/*all2*.jsonl（每轮实时落盘），日志 logs/baselines/2pct_*.log。
