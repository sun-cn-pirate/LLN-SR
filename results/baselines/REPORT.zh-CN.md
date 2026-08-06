# LLM-SR × PySR/uDSR 四基准初步对照

本报告是固定随机种子 1 的单次趋势对照，不代表统计显著，也不宣称严格复现论文 Table 1。搜索期间仅使用训练集；方程按训练误差选定并冻结后，才计算 ID/OOD 指标。统一采用 `NMSE = MSE / Var(y)`。

## 本地结果

| 方法 | 问题 | 状态 | 复杂度 | Train NMSE | ID NMSE | OOD NMSE | 墙钟秒 | 配置预算 | 原生搜索量 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek-llm-sr | oscillator1 | completed | — | 3.03954e-06 | 3.0393e-06 | 0.0315866 | 6054.34 | 4000 | 4000 |
| deepseek-llm-sr | oscillator2 | completed | — | 0.0013696 | 0.00136945 | 0.0164436 | 6259.49 | 4000 | 4000 |
| deepseek-llm-sr | bactgrow | completed | — | 0.106497 | 0.0932082 | 0.235256 | 5660.56 | 4000 | 4000 |
| deepseek-llm-sr | stressstrain | completed | — | 0.0649484 | 0.0719772 | 0.261016 | 5613.82 | 4000 | 4000 |
| pysr | oscillator1 | completed | 19 | 0.0032215 | 0.00322187 | 0.0812563 | 85.2101 | 800000 | 800000 |
| pysr | oscillator2 | completed | 18 | 0.00080284 | 0.000802995 | 0.311753 | 90.942 | 800000 | 800000 |
| pysr | bactgrow | completed | 18 | 0.526513 | 0.546057 | 1.41346 | 75.3961 | 800000 | 800000 |
| pysr | stressstrain | completed | 19 | 0.130875 | 0.133348 | 0.62596 | 50.7629 | 800000 | 800000 |
| udsr | oscillator1 | missing | — | — | — | — | — | — | — |
| udsr | oscillator2 | missing | — | — | — | — | — | — | — |
| udsr | bactgrow | missing | — | — | — | — | — | — | — |
| udsr | stressstrain | missing | — | — | — | — | — | — | — |

## Baseline 最佳方程

### pysr / oscillator1

- 状态：completed；停止原因：max_evals_or_timeout_or_internal_early_stop
- 方程：`sin(sin(((-0.58695155 * sin((sin(x) - -0.010134888) / 0.44012943)) / 2.3368056) * (0.35026082 + sin(sin(v)))))`

### pysr / oscillator2

- 状态：completed；停止原因：max_evals_or_timeout_or_internal_early_stop
- 方程：`sin((sin(t) / 3.2513368) - (x * ((5.2321076 + sin(x)) + ((x + x) + v))))`

### pysr / bactgrow

- 状态：completed；停止原因：max_evals_or_timeout_or_internal_early_stop
- 方程：`sin(sin(sin(0.0025282253)) * ((temp - pH) * exp(sin(pH) + (cos(pH) + sin(0.34357634)))))`

### pysr / stressstrain

- 状态：completed；停止原因：max_evals_or_timeout_or_internal_early_stop
- 方程：`sin(cos(temp / sin(sin(sin((strain - 0.028320197) + (sin(temp + (strain + strain)) + strain))))))`

### udsr / oscillator1

- 状态：missing；停止原因：—
- 失败信息：—

### udsr / oscillator2

- 状态：missing；停止原因：—
- 失败信息：—

### udsr / bactgrow

- 状态：missing；停止原因：—
- 失败信息：—

### udsr / stressstrain

- 状态：missing；停止原因：—
- 失败信息：—

## 论文公开值的非严格对照

论文 baseline 使用约 200 万次搜索，并报告 5 次运行中的最好值；这里是约等墙钟、单随机种子、每项最多 80 万搜索量的本地运行，因此不能把差异归因于算法本身。

| 方法 | 问题 | 论文 ID NMSE | 论文 OOD NMSE |
|---|---|---:|---:|
| pysr | oscillator1 | 0.0009 | 0.3106 |
| pysr | oscillator2 | 0.0002 | 0.0098 |
| pysr | bactgrow | 0.0376 | 1.0141 |
| pysr | stressstrain | 0.0331 | 0.1304 |
| udsr | oscillator1 | 0.0003 | 0.0007 |
| udsr | oscillator2 | 0.0032 | 0.0015 |
| udsr | bactgrow | 0.3322 | 5.4584 |
| udsr | stressstrain | 0.0502 | 0.1761 |

## 解释限制

- LLM-SR 的 1000 轮/4000 个 LLM 候选、PySR 的表达式评估数和 uDSR 的采样表达式数不是同一种计算单位；图表只比较最终冻结方程的指标。
- PySR 与 uDSR 的原生迭代轨迹和停止机制不同，不把原生 `iteration` 直接对齐。
- uDSR 使用官方 DSO v3.0.0 的 TensorFlow 1.x CPU 路径；若环境不兼容，失败状态和日志保留在结果目录，不用其他重构版替代。
- 测试集预测非法时保留失败，不回退选择另一条方程。

![最终 ID/OOD 对照](comparison_metrics.png)
