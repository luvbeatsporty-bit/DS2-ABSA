# 配置读取方案（Phase 1 设计说明）

> 本文件只描述**方案**，不实现推理、不加载模型。实际读取模块将在 Phase 2 实现。
> 示例配置：`app/config/settings.example.json`（不含本机绝对路径）。

## 1. 配置项说明

| 键 | 含义 | 示例值 | 备注 |
|---|---|---|---|
| `checkpoint_path` | 冻结 E3-A checkpoint 路径 | `<PROJECT_ROOT>/outputs/res14_e3a_oversample_20261206/checkpoints/best_dev_four_class.bin` | 只读，指向历史实验目录，禁止复制到 `app/` |
| `bert_model_path` | BERT 基础模型名 | `bert-base-uncased` | 用本地 HF 缓存 + `HF_HUB_OFFLINE=1`，不写死本机缓存路径 |
| `device` | 推理设备 | `mps` | MPS 不可用时回退 `cpu` |
| `max_length` | 输入最大长度 | `128` | 与训练一致，过长评论会被截断 |
| `random_seed` | 随机种子 | `123` | 与实验一致，保证可复现 |
| `upload_dir` | 上传 CSV 目录 | `data/uploads` | 相对 `app/` 根 |
| `result_dir` | 推理结果目录 | `data/results` | 相对 `app/` 根 |

## 2. 路径解析规则（避免写死绝对路径）

示例配置中使用两类占位符/相对路径，Phase 2 读取时按以下规则解析：

1. `<PROJECT_ROOT>` → 研究项目根 `${WORKSPACE}/DS2-ABSA-main（原数据集）`，由环境变量 `RI_PROJECT_ROOT` 提供；未设置时从 `app/` 位置推导（上两级目录下的研究项目根）。
2. `data/uploads`、`data/results` 等相对路径 → 相对 `app/` 工程根解析（即 `${WORKSPACE}/app/data/...`）。
3. `bert_model_path` 保持模型名，不展开为缓存绝对路径；缓存位置由 `HF_HOME` / 默认 `~/.cache/huggingface` 决定。
4. 本机实际配置不提交到公共示例：复制 `settings.example.json` 为 `settings.json`（已被 `.gitignore` 排除）后填写真实路径。

## 3. 读取流程（Phase 2 实现要点）

```
1. 定位 app/config/settings.json（不存在则回退 settings.example.json，并提示为示例）
2. json.load 读取为 dict
3. 解析 <PROJECT_ROOT> 占位符与相对路径（规则见上）
4. 校验必填键存在、checkpoint 文件存在（只读 stat，不加载）
5. device 可用性检测：torch.backends.mps.is_available() 决定 mps/cpu
6. 返回只读配置对象，供推理层使用
```

## 4. 约束

- 配置读取本身**不加载模型、不做推理、不训练**。
- checkpoint 只通过路径引用；任何代码不得写入其所在目录。
- 不把本机绝对路径（如 `${HOME}/...`）写入 `settings.example.json`；真实路径只放本地 `settings.json`。
