# 候选发布草案 v0.5.0-draft（阶段 5）

状态：**候选草案，未发布**。仅允许影子模式和展示模式；按风险目标自动放行未通过验收。
发布日期：待外部走查与并发压测完成后确定。

## 1 变更摘要

1. 新增置信度校准模块 `src/calibration.py`：ECE、Brier、可靠性分箱、
   `PlattCalibrator`、`IsotonicCalibrator`，均可 JSON 序列化。
2. 新增阶段 5 受控评估 `scripts/phase5_calibration.py`，输出
   `results/phase5/calibration_eval.json` 与 `models/phase5/calibration_policy.json`。
3. 基线模型不变：`models/phase4/fusion_no_h_lr-v1.joblib`，sha256
   `7a9dd9c326aebdb8049a0cbb3acfb37bad856120b40dea3d2ddd1e5e925ed86b`。
4. 新增测试 `tests/test_calibration.py`（校准器、指标、策略一致性、结果契约）。
5. 新增监控计划 `docs/PHASE5_MONITORING.md`。

## 2 策略配置

```json
{
  "model_version": "fusion_no_h_lr-v1 + platt-calibration-v1",
  "tau_base": 0.2,
  "tau_platt": 0.247,
  "platt": {"type": "platt_top1_calibrator", "n_fit": 10159,
            "slope": 0.26230190143618176, "intercept": -0.752100962878302},
  "recommended": "E1_platt"
}
```

推理顺序：`raw top-1 概率 p → p_cal = sigmoid(0.2623·logit(p) − 0.7521)`；
弃权阈值用 `τ_cal = 0.247` 等价于原来的 `τ_raw = 0.200`。
`isotonic_reference_only` 只保留作对照，**不得**进入推理路径。

## 3 验收证据

| 检查项 | 结果 | 证据 |
|---|---|---|
| 主方案与基线同一 operating point | 覆盖率 0.8502＝0.8502，答案集完全相同 | `calibration_eval.json` → `results` |
| 校准改善 ECE | 0.0705 → 0.0309，差值 95% CI [−0.0488, −0.0292] | `bootstrap.diff_vs_B0.E1_platt` |
| 校准改善 Brier | 0.1910 → 0.1813，差值 95% CI [−0.0108, −0.0085] | 同上 |
| 不重训迁移到部署产物 | ECE 0.0749 → 0.0270，覆盖率 0.8924 不变，映射阈值 0.2468 | `transfer_check` |
| 对照 isotonic | 覆盖率降至 0.7565，唯一分数仅 41 个，最大并列 0.5361 | `results.E2_isotonic`、`score_diagnostics` |
| 目标风险自动弃权 | 四个目标全部未达标（实际 0.7384–0.7862） | `risk_control` |
| 子组审计 | 无叙事 ECE 0.0727→0.0399；有叙事 0.0484→0.0645（变差） | `results.*.by_narrative` |
| 成本 | 2 个参数；校准 0.171 ms/1000 条；评估重训 103.1 s | `cost` |
| 测试 | `pytest tests/test_calibration.py` 全通过 | 本地运行记录 |

## 4 已知限制（发布说明必须保留）

- 受控评估的 B0 在 85% 拟合段重训，测试覆盖率 0.8502 低于阶段 4 部署模型的 0.8924；
  两者不可直接横比，主比较只在同一拟合段内成立。
- 有叙事子组的校准反而变差；在分层校准完成前，不对该子组做风险承诺。
- 目标风险阈值在时间外测试块上未达标，因此不开放自动放行。
- 没有外部用户走查与并发压测；S0–S2 的准入条件见监控计划。

## 5 回滚

删除 `calibrated_confidence` 字段并停用策略文件即可回到阶段 4 行为（τ=0.200）。
基线产物与阈值均未修改，回滚不需要重训。
