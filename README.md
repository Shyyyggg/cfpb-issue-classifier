# CFPB 投诉问题类型分类器

基于 CFPB 消费者投诉数据库，给定投诉的结构化字段与叙事文本，
预测其问题类型（Issue）。本仓库为课程项目的累积提交：

- **阶段 1**（tag `phase-1-submission`）：问题定义 + 规则基线原型。
- **阶段 2**（tag `phase-2-submission`）：数据与实验设计——数据字典、
  探索性分析、防泄漏时间外划分、TF-IDF + 逻辑回归文本基线。
- **阶段 3**（tag `phase-3-submission`）：比较建模研究——统一评估口径、元数据/文本/融合
  多方法对照、bootstrap 置信区间、消融与错误分析。见 `README_PHASE3.md`。
- **阶段 4**（tag `phase-4-submission`）：集成系统与评估——把唯一部署模型 A3（`fusion_no_h_lr-v1`，
  `feature_mode=fusion_no_indicator`，τ=0.200）固化成可加载产物，提供 HTTP（FastAPI）与 CLI 两个入口，
  含输入校验、置信度/域外弃权、结构化日志、系统级评估与 16,545,376 行全量实测。
  报告见 `shaofeixiang_shenyong_phase4_report.pdf`，产物与模型卡见 `models/phase4/`。
- **阶段 5**（tag `phase-5-submission`）：创新、部署与最终综合——在冻结的 A3 上增加 2 参数
  Platt 置信度校准层，并受控评估“按目标错误率的弃权”。固定测试集同一点上 ECE 0.0705→0.0309、
  Brier 0.1910→0.1813，答案集不变；风险目标在测试集全部未达标，因此只进入展示模式。
  报告见 `shaofeixiang_shenyong_phase5_report.pdf`，策略文件见 `models/phase5/calibration_policy.json`，
  监控计划见 `docs/PHASE5_MONITORING.md`。

## 环境设置

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

要求 Python ≥ 3.10。核心流水线仅依赖标准库；`pytest` 用于测试，`matplotlib` 用于图表。

## 数据获取

1. 从 CFPB 官网下载消费者投诉 CSV（Consumer Complaint Database），
   放置于本机任意路径（约 8.9 GB，16,545,376 条记录，截至 2026-07-05）。
2. 仓库内 `data/sample.csv` 为前 5,000 条有效记录样本，仅供测试与演示，
   不代表全量分布。

## 运行评估（可复现）

```bash
# 全量流式抽样评估（约 3 分钟，内存 O(sample)）
python -m src.evaluate --data /path/to/complaints.csv --sample 200000 --seed 42 \
    --out results/baseline_eval.json

# 快速演示（使用仓库内样本）
python -m src.evaluate --data data/sample.csv --sample 4000 --seed 42
```

蓄水池抽样与训练/测试划分均由 `--seed` 固定，同一环境重复运行结果完全一致。

## 运行测试

```bash
pytest tests/ -v        # 87 个测试（阶段 2–5）
```

## 一键验证（推荐）

```bash
python tools/verify.py
```

依次执行：全部自动化测试 → 样本数据评估流水线 → 重新生成图表 → 产物完整性
检查。全部通过时输出 `4/4 通过` 并以退出码 0 结束；任一失败则退出码 1。

## 阶段 2 数据与实验设计

```bash
# 探索性分析（类别不平衡、缺失模式、叙事披露率趋势）
python -m src.eda --data /path/to/complaints.csv --sample 300000 --seed 42 \
    --out results/eda_report.json

# 防泄漏划分（时间外 + 消费者级去重 + 泄漏检查）
python -m src.split --data /path/to/complaints.csv --sample 300000 --seed 42 \
    --out results/split_report.json

# 文本基线（TF-IDF + 逻辑回归，5 种子置信区间）
python -m src.text_baseline --data /path/to/complaints.csv --sample 200000 \
    --seed 42 --seeds 42 43 44 45 46 --out results/text_baseline_eval.json

# 生成数据字典
python -m src.datadict --out docs/data_dictionary.md

# 生成阶段 2 图表
python tools/figures_phase2.py
```

## 阶段 3 比较建模（进行中）

```bash
# 冒烟测试（仓库自带 sample.csv，仅验证代码路径，分数无参考意义）
python -m scripts.run_phase3 --data data/sample.csv --sample 5000 \
  --models majority,product_rule,meta_lr,text_lr,fusion_lr \
  --n-boot 200 --out results/phase3/smoke.json

# 全量对照（需要本地 complaints.csv）
python -m scripts.run_phase3 --data /path/to/complaints.csv --sample 200000 \
  --models majority,product_rule,meta_lr,text_lr,fusion_lr,fusion_no_h_lr,fusion_lgbm \
  --tune --n-boot 1000 --out results/phase3/results.json
```

阶段 3 的核心不是「刷高分」，而是在同一 split、同一标签集上比较元数据、
文本与融合模型，并用 bootstrap CI 和配对检验判断差异是否显著。
详细说明见 `README_PHASE3.md`。

## 阶段 4 集成系统（HTTP + CLI）

```bash
# 1) 固化模型产物（读 data/cache 里的固定 split，不重扫 CSV）
python -m scripts.train_final

# 2) 启动接口，OpenAPI 文档在 /docs
python -m scripts.serve_api --host 127.0.0.1 --port 8000

# 3) 命令行等价用法
python -m scripts.predict_cli --product "Credit card" --narrative "I disputed a charge ..."

# 4) 系统级评估 + 演示场景
python -m scripts.system_eval
python -m scripts.run_demo
```

系统在置信度低于 τ（验证集选出，默认目标覆盖率 0.88）或产品线不在训练词表内时**弃权**，
返回 `abstained=true` 与原因，而不是硬给一个类别。接口契约见 `docs/PHASE4_API.md`。

## 阶段 5 置信度校准与风险受控弃权

```bash
# 1) 受控评估（约 3–4 分钟，读缓存 split；写结果与策略文件）
python scripts/phase5_calibration.py

# 2) 带校准层的命令行输出（可选；不传 --calibration 时与阶段 4 完全一致）
python -m scripts.predict_cli --product "Debt collection" \
    --calibration models/phase5/calibration_policy.json

# 3) 带校准层的 HTTP 接口（可选；也可用环境变量 CALIBRATION_POLICY）
python -m scripts.serve_api --calibration models/phase5/calibration_policy.json

# 4) 阶段 5 图表
python scripts/make_figures_phase5.py
```

校准层是 2 参数 Platt 映射 `p_cal = sigmoid(0.2623·logit(p) − 0.7521)`，不重训、不改预测；
τ=0.200 映射为 τ_cal=0.247，答案集与覆盖率不变。输出新增可选字段 `calibrated_confidence`。
**仅允许展示（S1），不允许按风险目标自动放行（S2）**；发布形态与监控阈值见
`docs/PHASE5_MONITORING.md`，候选发布说明见 `docs/PHASE5_RELEASE_DRAFT.md`。

## 重新生成报告图表

```bash
python tools/figures.py          # 阶段 1 图表
python tools/figures_phase2.py   # 阶段 2 图表
python -m scripts.make_figures   # 阶段 3 图表（support 分箱补充图）
python -m scripts.make_figures_phase4   # 阶段 4 架构图与系统评估图
```

## 仓库结构

```
src/parser.py       流式 CSV 解析、字段校验、产品名归一化
src/sampler.py      蓄水池抽样与确定性训练/测试划分
src/baseline.py     规则基线（Product→高频 Issue）与多数类对照基线
src/evaluate.py     准确率/宏 F1 评估（指标自行实现，可审查复算）
src/split.py        时间外划分 + 消费者级去重 + 泄漏检查（阶段 2）
src/eda.py          探索性分析（阶段 2）
src/text_baseline.py TF-IDF + 逻辑回归文本基线（阶段 2）
src/datadict.py     数据字典生成（阶段 2）
src/features.py     阶段 3 特征：元数据/文本/融合，只在训练集 fit
src/models.py       阶段 3 模型：规则、元数据 LR、文本 LR、融合 LR、消融 A3（fusion_no_h_lr）、LightGBM
src/metrics.py      阶段 3 统一评估：固定标签宏 F1、bootstrap CI、配对检验
src/experiment.py   阶段 3 实验流程：缓存 split、时间验证集、测试集只评估一次
src/service.py      阶段 4 推理服务：输入校验、弃权策略、结构化输出与日志
scripts/train_final.py    阶段 4 固化模型产物 + 模型卡（sha256、git commit、τ）
scripts/serve_api.py      阶段 4 FastAPI 接口（/health /model /labels /predict）
scripts/predict_cli.py    阶段 4 命令行入口（与 HTTP 共用同一套校验）
scripts/system_eval.py    阶段 4 系统级评估：覆盖率、延迟、异常输入、规则基线对照
scripts/run_demo.py       阶段 4 五个端到端演示场景（含域外输入 3b/3c）
scripts/batch_full_a3.py  阶段 4 A3 全量流式批处理（16,545,376 行实测）
src/calibration.py        阶段 5 校准器与 ECE/Brier/可靠性分箱（可 JSON 序列化）
scripts/phase5_calibration.py  阶段 5 受控评估（B0/E1/E2、bootstrap、子组、风险目标、迁移核对）
scripts/make_figures_phase5.py 阶段 5 可靠性曲线与风险目标验收图
scripts/            阶段 3 一键实验入口
configs/            阶段 3 实验配置
tools/              样本提取与图表生成脚本
tests/              自动化测试（含边界输入、防泄漏与 CI 检查）
docs/               数据字典、提示词记录等文档
```

## 公开声明

- 数据来源：CFPB Consumer Complaint Database（公开数据）。
- 生成式 AI 辅助：本项目的代码框架与报告初稿使用了 AI 助手辅助生成，
  全部数字均来自本地可复现运行；团队成员负责审查与验证。
