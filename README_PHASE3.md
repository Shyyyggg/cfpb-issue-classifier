# 阶段 3 实现说明（比较建模研究）

这套代码是在阶段 2 仓库上的增量，不改阶段 2 的 `parser.py` / `sampler.py` / `split.py` 主流程，只新增特征、模型、统一评估和实验入口。

## 文件

```text
src/features.py     元数据 / 文本 / 融合特征；只在训练集 fit
src/models.py       6 个模型：majority、product_rule、meta_lr、text_lr、fusion_lr、fusion_lgbm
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
  --models majority,product_rule,meta_lr,text_lr,fusion_lr ^
  --n-boot 200 ^
  --out results/phase3/smoke.json
```

### 2. 全量实验（需要本地 complaints.csv，约 8.9 GB）

```bash
python -m scripts.run_phase3 ^
  --data /path/to/complaints.csv ^
  --sample 200000 ^
  --models majority,product_rule,meta_lr,text_lr,fusion_lr,fusion_lgbm ^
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

- 仓库完整测试 `pytest tests/ -v`：**40 个测试通过**（含阶段 2 回归）。
- `tests/test_features.py`、`tests/test_metrics.py` 共 9 个阶段 3 单元测试通过。
- 5 个模型（majority / product_rule / meta_lr / text_lr / fusion_lr）已在
  `data/sample.csv` 上完成冒烟实验。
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

### 缺失文本

约 77% 的记录没有叙事。空叙事得到全零 TF-IDF，另加 `has_narrative` 指示变量；融合模型可以自己学“有没有文本”的差异。

### 置信区间

`src/metrics.py::macro_f1_ci` 对测试集做**分层 bootstrap**（每个类内重采样，保持类别比例），默认 1,000 次，输出 2.5%–97.5% 区间。`paired_bootstrap_diff` 用同一组重采样索引比较两个模型，CI 不跨 0 才算显著。

## 结果文件

`results/phase3/results.json` 包含：

- `split`：训练/验证/测试样本数、有叙事测试数、去重统计；
- `results[]`：每个模型的 accuracy、macro F1、95% CI、尾部宏 F1、weighted F1、耗时、每类指标、Top 混淆对、有/无叙事子组；
- `comparisons[]`：各模型相对 `fusion_lr` 的配对 bootstrap 差值、CI、p 值。

报告里的核心表可以直接由 `format_table(payload)` 生成。

## 下一步要补的

1. 在 `configs/phase3.json` 里把 `models` 和超参数固定下来，跑 3 个种子，报告均值±标准差。
2. 补 `notebooks/03_error_analysis.ipynb`：混淆矩阵、每类 F1 vs support、模型不一致案例、50 条人工错误归类。
3. 用 `fusion_lr` vs `text_lr` vs `meta_lr` 的配对 CI 写“模型选择决策”，不要只选宏 F1 最高。
4. 生成图表：核心比较（带 CI）、子组对比、消融、混淆矩阵。
5. 报告按指导 6–8 页，结构：建模假设 → 方法 → 实验方案 → 结果 → 错误分析 → 模型选择 → 局限 → 下一阶段 → 贡献 → 参考。
6. 打 tag：`phase-3-submission`。