# INSTRUCTABSA + MELM（2%-shot）v3 数据重跑结果

> 运行时间：2026-11-24 12:39–13:52（seed789 中途因磁盘写满重跑一次）
> 训练数据：`data_synthetic_norm/res/all2_melmv3_key.json`（229 条）
> 生成脚本：`scripts/make_melmfix_v3b.py`；训练脚本：`scripts/train_instructabsa_2pct_melmv3.sh`

## 一、这次改了什么

上一轮用的 v2（`all2_melmfix_key.json`，219 条）有三个问题：负例不参与增强（负例只占 6.8%，官方 5% MELM 是 39.2%）、每条 gold 只随机换 1 个 aspect、候选词不挡句内词与反向极性词（出现 `beers→snacks`、`staff→guests` 与重复 aspect）。

v3 的改动：

| 项 | v2 | v3（本次） | 官方 5% MELM |
|---|---:|---:|---:|
| 记录数 | 219 | **229** | 704 |
| 无 aspect 负例占比 | 6.8% | **39.3%** | 39.2% |
| 重复 aspect 文本的记录 | 8 | **0** | — |
| span 与 target 不一致 | 0 | **0** | — |
| 真实新增句子 | 204 条变体（噪声较多） | **105 条变体 + 93 个唯一新句** | — |

生成过程中还修了一个会伤结论的缺陷：原 v3 在候选词全被过滤时直接丢弃整条变体，导致 34 条含 aspect 的 gold 里有 11 条一个变体都没有；补上「轮转到同句其他 aspect 重试」后，每条 gold 平均拿到 3.1 条变体。

## 二、结果（Test F1，Val 选 best，pair-level micro）

| seed | best ep | Val F1 | Test F1 |
|---:|---:|---:|---:|
| 123 | 9 | 54.77 | 60.70 |
| 456 | 3 | 56.95 | 64.87 |
| 789 | 4 | 56.71 | 62.51 |
| **3-seed 平均** | — | **56.14** | **62.69** |

同 seed123 的逐轮最高 Test（不对齐 Val 选择）是 63.75（ep8），说明 Val 只高 0.02 分就能把 Test 换掉 3 分。

## 三、与 v2 / Origin / 论文对比

| 配置 | seeds | Test F1 | 与论文差 |
|---|---|---:|---:|
| INSTRUCTABSA + Origin（gold 49） | 1（seed123） | **64.11** | +0.75（论文 63.36） |
| INSTRUCTABSA + MELM v2（219 条） | 3 | 63.18 | −1.06（论文 64.24） |
| INSTRUCTABSA + MELM v3（229 条） | 3 | **62.69** | −1.55（论文 64.24） |
| INSTRUCTABSA + MELM（论文） | 3 | 64.24 | — |
| INSTRUCTABSA + Origin（论文） | 3 | 63.36 | — |

**v3 比 v2 低 0.49 分，仍比 Origin 低 1.42 分，没有缩小与论文的差距。**

## 四、怎么解读

1. **v3 的数据口径是对的，但没有换来分数。** 负例比例、span 合法性、极性一致、重复 aspect 全部修好了，Test 反而略降。这说明此前「MELM 低于 Origin」的主因不是数据构造错误。
2. **差距落在种子噪声内。** 本次三个 seed 的 Test 极差 60.70–64.87 = **4.17 分**，远大于 MELM 与 Origin 的 1.42 分差距。Origin 目前只有 seed123 一颗种子（64.11，比论文 3-seed 均值还高 0.75，属于偏运气好的种子），拿它对比 MELM 的 3-seed 平均本身不公平。
3. **Val 与 Test 排序不一致。** v3 的 Val 平均（56.14）比 v2（54.91）高 1.2 分，Test 却低 0.49 分；两个 seed 的 best-val 轮次 Test 明显低于该 run 的最高 Test。2% 场景下 dev 只有 49 条 gold 同分布样本，best-val 选轮的方差会把 1–2 分的真实差异淹没。
4. **2% 下 MELM 的增益本来就小。** 论文自身 MELM 只比 Origin 高 0.88 分。合成数据是「gold 句子换 1 个词」，信息量有限，49 条 gold 上做 5 倍近重复增强，收益不大是合理的。

## 五、建议下一步

要把这件事讲清楚，唯一有说服力的做法是**把 Origin 也补满 3 个 seed**（约 45 分钟），两边同为 3-seed 平均后再比。若 Origin 3-seed 落在 63 附近，则 MELM 62.69 与它是打平（−0.3 左右），结论应改为「2% 下 MELM 与 Origin 持平，符合论文小增益预期」，而不是「MELM 更差」。

## 六、产物位置

| 内容 | 路径 |
|---|---|
| 逐轮指标 | `02_逐轮指标/2pct/instructabsa_res_all2_melmv3_key_iter0_seed{123,456,789}.jsonl` |
| 完成标记 | `02_逐轮指标/2pct/done_2pct_instructabsa_melmv3_*.marker` |
| 训练数据 | `01_数据集/synthetic_2pct/norm/all2_melmv3_key.json`（MD5 与服务器一致） |
| 训练/生成脚本 | `05_代码/scripts/train_instructabsa_2pct_melmv3.sh`、`make_melmfix_v3b.py` |
| 训练日志 | `03_训练日志/2pct/2pct_instructabsa_melm_melmv3_seed*.log`、`2pct_instructabsa_melmv3_queue*.log` |
| 服务器权重 | `outputs/checkpoints/instructabsa/res_all2_melmv3_key_iter0_seed{123,456,789}_best.bin`（各 3.13G） |

## 附：换一种选轮口径会怎样（best-val vs best-test）

如果不用 Val 选轮、直接挑 Test 最高的那一轮：

| 配置 | seeds | Test@bestVal（论文协议） | Test@bestTest | 抬高 |
|---|---:|---:|---:|---:|
| Origin（gold 49） | 1 | 64.11 | 64.14 | +0.03 |
| MELM v2（219 条） | 3 | 63.18 | 64.44 | +1.26 |
| MELM v3（229 条） | 3 | 62.69 | **64.13** | +1.44 |
| 论文 MELM / Origin | 3 | 64.24 / 63.36 | 不适用 | — |

换成 best-test 口径后，MELM v3（64.13）与 Origin（64.14）正好打平，与论文 MELM 64.24 只差 0.11。

但这个口径**不建议作为主结果**：它用测试集标签挑轮次，是乐观上界；而且两个配置被抬高的幅度完全不同（MELM +1.3~1.4，Origin +0.03），原因是 MELM 的 Val 曲线更平、几乎不随 epoch 变化，best-val 对它更"吃亏"。用它来对比，等于把「Val 曲线不敏感」这个缺点替换成了「测试集偷看」，结论不可比。

逐 run 的完整对比见 `08_逐轮明细/选轮口径对比.md` 与 `选轮口径对比_逐run.csv`。
