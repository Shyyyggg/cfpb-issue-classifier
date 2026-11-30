# 阶段 3 实现说明（比较建模研究）

这套代码是在阶段 2 仓库上的增量，不改阶段 2 的 `parser.py` / `sampler.py` / `split.py` 主流程，只新增特征、模型、统一评估和实验入口。

## 文件

```text
src/features.py     元数据 / 文本 / 融合特征；只在训练集 fit
src/models.py       7 个模型：majority、product_rule、meta_lr、text_lr、fusion_lr、fusion_no_h_lr（消融 A3）、fusion_lgbm
src/metrics.py      固定标签宏 F1、分层 bootstrap CI、配对检验、子组、混淆对
src/experiment.py   统一实验流程：缓存 split -> 时间验证集 -> 选参 -> 测试集只评估一次
scripts/run_phase3.py  一键入口
configs/phase3.json    实验配置
tests/test_features.py、tests/test_metrics.py
```

## 快速开始

先安装依赖（Python ≥ 3.10）：

```bash
pip install -r requirements.txt
```

### 1. 冒烟测试（用仓库自带 5,000 行 sample.csv）

```bash
python -m scripts.run_phase3 ^
  --data data/sample.csv ^
  --sample 5000 ^
  --models majority,product_rule,meta_lr,text_lr,fusion_lr,fusion_no_h_lr ^
  --n-boot 200 ^
  --out results/phase3/smoke.json
```

### 2. 全量实验（需要本地 complaints.csv，约 8.9 GB）

```bash
python -m scripts.run_phase3 ^
  --data /path/to/complaints.csv ^
  --sample 200000 ^
  --models majority,product_rule,meta_lr,text_lr,fusion_lr,fusion_no_h_lr,fusion_lgbm ^
  --tune ^
  --n-boot 1000 ^
  --out results/phase3/results.json
```

第一次会流式解析 CSV 并缓存 `data/cache/split_200000_42_0.2.pkl`，后续实验直接复用，保证所有模型同一 split。

### 3. 跑测试

```bash
pytest tests/ -v
```

## 验证状态

- 仓库完整测试 `pytest tests/ -v`：**49 个测试通过**（含阶段 2 回归）。
- 阶段 3 单元测试 18 个：`test_features.py` 6、`test_metrics.py` 5、`test_ablation_protocol.py` 7。
- 6 个模型（majority / product_rule / meta_lr / text_lr / fusion_lr / fusion_no_h_lr）已在
  `data/sample.csv` 上完成冒烟实验（`results/phase3/smoke_a3.json`）。
- 注意：sample.csv 太小，冒烟分数没有参考意义，只用于验证代码路径。

全量 `complaints.csv` 的正式结果需要本地运行，不能把 sample 的数字写进报告。

## 关键设计

### 同一口径

- 所有模型使用同一个时间外 split：`sample=200000, seed=42, test_ratio=0.2`。
- 宏 F1 固定用测试集真实出现的标签集 `labels` 计算；未预测到的类记 0，不再使用 `y_true ∪ y_pred` 的动态分母。
- 文本模型只在 1,469 条有叙事子集上训练/评估，宏 F1 用该子集自己的标签集（与阶段 2 口径一致）；融合模型用全量 16,931 和完整标签集。表里的“子集”列会标清楚，不能把两列混在一起比。
- 文本 vs 融合的“文本增益”要在**同一 1,469 条子集**上单独算；全量表只用于比较元数据/融合/规则。

### 防泄漏

- `FeatureBuilder` 只在训练集 fit；验证/测试只 transform。
- 明确排除 `sub_issue`（issue 子类）、`company_response`、`timely_response`、`company_public_response`、`date_sent_to_company`。
- 超参数只在训练集内部的时间验证集上选；测试集只评估一次。
- 公司名只保留训练集出现 ≥50 次的取值，其余归 `OTHER`，避免高基数过拟合。

### 消融 A3（去掉 has_narrative 指示变量）

`FeatureBuilder.transform` 的 `mode="fusion_no_indicator"` 输出 `[M; T]`，
与 `mode="fusion"` 的 `[M; T; h]` **只差最后一列**，列顺序与数值完全一致
（`tests/test_features.py::test_fusion_no_indicator_drops_only_the_indicator` 守住这一点）。

用途：A0（fusion_lr）与 A3（fusion_no_h_lr）的差值，才是“告诉模型有没有叙事”
这件事本身的贡献；A0 与 A1（meta_lr）的差值则混合了文本内容与指示变量两种效应。

### 消融对比的五条硬约束（`check_ablation_protocol` 自动校验，不满足直接抛错）

| 约束 | 落实方式 |
|---|---|
| 同名模型 | A3 与 A0 同为 `LogisticRegression`，只是 `mode` 不同；结果里 `ablation_of="fusion_lr"` |
| 同一超参 | A3 **不选参**，`run_one(fixed_params=...)` 直接继承 A0 本轮的 `params`，`params_from="fusion_lr"` |
| 全量测试 | 两者 `eval_subset="full"`，测试 `n` 与 `n_labels` 相同 |
| 同一次运行 | `order_models()` 保证 A0 先跑、A3 后跑，同一 split 缓存、同一 seed、同一份 `results.json`；只请求 A3 时会自动补上 A0 |
| 分整体和子组 | `results[].test` 给整体指标，`results[].subgroups` 给“有叙事 / 无叙事”两组（各自用自己的标签集） |

`run_phase3.py` 结束时会打印一行校验结论，例如：
`fusion_no_h_lr vs fusion_lr：同名模型=✓，同一超参=✓，全量测试=✓，同一标签集=✓，子组报告=✓`

`results.json` 的 `protocol` 字段记录同一份校验结果，`comparisons` 里已有
`fusion_no_h_lr vs fusion_lr` 的配对 bootstrap 差值、95% CI 与 p 值。

### 缺失文本

约 77% 的记录没有叙事。空叙事得到全零 TF-IDF，另加 `has_narrative` 指示变量；融合模型可以自己学“有没有文本”的差异。

### 置信区间

`src/metrics.py::macro_f1_ci` 对测试集做**分层 bootstrap**（每个类内重采样，保持类别比例），默认 1,000 次，输出 2.5%–97.5% 区间。`paired_bootstrap_diff` 用同一组重采样索引比较两个模型，CI 不跨 0 才算显著。

## 结果文件

本阶段的结果按用途分三批保存（没有合并成单个 `results.json`，因为三次运行的时间与内存条件不同）：

- `results/phase3/a3_200k.json`：A0（`fusion_lr`）与 A3（`fusion_no_h_lr`）的同一次运行，含消融协议自检；
- `results/phase3/core_5.json`：五个模型（含 `text_lr`）的第二批，A0 数值与上一批逐位一致；
- `results/phase3/lgbm_pair.json`：A0 与 M4（`fusion_lgbm`）的配对运行；
- `results/phase3/convergence_200k.json`：`max_iter=300` vs `2000` 的收敛检验。

每个文件都包含 `split`、`results[]`（accuracy / macro F1 / 95% CI / 尾部宏 F1 / 每类指标 / Top 混淆对 / 子组）、`comparisons[]`（相对 `fusion_lr` 的配对 bootstrap）。报告里的核心表由 `format_table(payload)` 生成。

## 提交状态

已完成：三批主结果、消融协议校验、收敛检验、两图、报告 PDF、双人标注表（`annotation_sheet.csv`），以及提交前补齐的四项补充实验：

1. 逐条预测落盘 → `deep_dive.json`：不一致样本 2,205 条、表示问题按有无叙事拆分（§6.4、§6.5）；
2. 子组内配对 bootstrap → 表 3 三个差值有区间，无叙事 +0.0097 与 0 不可区分（§5.3）；
3. 第二切点 `--cut-date 2024-07-01` → `cut_2024_07.json`：融合领先元数据 +0.0391、A3 −0.0023（§8）；
4. 三种子 42／43／44 → `seed_43.json`、`seed_44.json`：绝对水平 0.202 ± 0.017，配对差 +0.0334 ± 0.0036（§5.1）。

仍待办（详见报告 §9）：

5. 两人各标 200 条，用 `scripts/compute_kappa.py` 算 Cohen's κ；
6. 补 §6.6 的 1–2 条脱敏案例；
7. 更早的时间切点与预训练语言模型对照。
