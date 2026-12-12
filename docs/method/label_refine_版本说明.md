# label_refine.py 版本对比与 canonical 版本说明

## 一、两个版本

| 标记 | SHA256 | 出现位置 |
|---|---|---|
| 版本 A | `9f51e66a3ed0f63f6f8bea71bb36f1971a8e56ed5c6043063863db9fd5887fa0` | `DS2-ABSA-main（原数据集）/postprocess/label_refine.py`；`代码合集/实验 2消融实验（总）/DS2-ABSA-main/postprocess/label_refine.py` |
| 版本 B | `f135cc42d08b932b7106c01046b1959f1194844b9a7b5614e4f78f49ee542fba` | `代码合集/实验1 数据增强（总）/05_代码/postprocess/label_refine.py`；`实验1（5%）/01_代码_DS2-ABSA-main/`；`实验 3标签-情感对齐实验（总）/DS2-ABSA-main/postprocess/label_refine.py` |

## 二、精确 diff（A → B）

`diff A B` 仅两处、共 6 行，全部位于文件头部的 import / 路径处理：

```
5a6
> import sys
7a9,14
> # Allow both ``python -m postprocess.label_refine`` and a direct
> # ``python postprocess/label_refine.py`` invocation.
> REPO_ROOT = Path(__file__).resolve().parents[1]
> if str(REPO_ROOT) not in sys.path:
>     sys.path.insert(0, str(REPO_ROOT))
>
```

## 三、功能差异逐项核对

| 检查项 | 结论 |
|---|---|
| 函数差异 | 无。A、B 的函数集合与函数体完全一致：`fuzzy_matching`、`pattern_for`、`clean_fuzzy_aspect`、`locate_aspect`、`normalize`、`load_raw_records`、`load_records`、`main` |
| 规则归一化是否变化 | **否**。`normalize()`、`pattern_for()`、`clean_fuzzy_aspect()`、`locate_aspect()` 字节级一致 |
| 模糊匹配是否变化 | **否**。`fuzzy_matching()` 完全一致（fuzzywuzzy `process.extractOne` + difflib cutoff=0 回退） |
| SENTIMENTS 集合 | 一致（positive/negative/neutral/conflict） |
| CLI 参数与输出逻辑 | 一致 |
| 唯一差异 | 版本 B 多 `import sys` + `REPO_ROOT` sys.path 插入，使脚本可被直接 `python postprocess/label_refine.py` 执行；版本 A 仅支持 `python -m` |

## 四、三组实验实际使用的版本与调用方式

- 三组实验一致使用模块方式调用：`python -m postprocess.label_refine`（证据：`实验1总/05_代码/scripts/{train_2pct_one,refine_and_train_iterk,train_tagbert_ds2_full,train_instructabsa_ds2_full,run_synthesis_backbone}.sh`；`实验2/DS2-ABSA-main/scripts/refine_and_train_iterk.sh`；`实验3/DS2-ABSA-main/scripts/refine_and_train_iterk.sh`；主工程 `scripts/refine_and_train_iterk.sh`）。
- 关键推论：版本 B 多出的 sys.path 代码**仅在直接执行脚本文件时生效**，在三组实验采用的 `-m` 调用下完全不执行。因此两版对三组实验结果的影响**严格为零**。
- 版本归属：实验一（总归档）、实验一（5%）、实验三用版本 B；实验二、主工程原始副本用版本 A。两个版本都曾产出正式结果，且结果一致。

## 五、canonical 版本决定

- **选定版本 B（SHA `f135cc42…542fba`）作为 canonical 源码**（复制为 `src/postprocess/label_refine.py`）。
- 理由（不依据文件修改时间，仅依据功能事实）：
  1. 版本 B 是版本 A 的**功能超集**——多出的 6 行是向后兼容的路径处理，不改变任何已有调用的行为；`python -m postprocess.label_refine` 在两版下行为完全相同。
  2. 版本 B 被实验一主归档「（总）」与实验三「标签质量分析」这两个最终归档采用。
  3. 规则归一化与模糊匹配函数字节级一致，选 B 不会改变任何历史实验结果。
- 版本 A 作为历史版本保留在 `docs/method/_historical/label_refine_9f51e66a.py`（原始副本，逐字节一致），并在本说明中保留 SHA 对照。**不覆盖、不删除任何原始文件**。

## 六、对实验结果的影响

结论：**无影响**。三组正式实验的数值、配置与日志均不改动；本决定仅影响整理副本中 `src/` 下保留哪一份源码。

## 七、状态

已完成对比与决定；未修改任何原始文件，未改动任何实验数据。
