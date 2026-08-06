# LLM-SR × PySR/uDSR 四基准初步对照

本报告是固定随机种子 1 的单次趋势对照，不代表统计显著，也不宣称严格复现论文 Table 1。搜索期间仅使用训练集；方程按训练误差选定并冻结后，才计算 ID/OOD 指标。统一采用 `NMSE = MSE / Var(y)`。

## 本地结果

| 方法 | 问题 | 状态 | 复杂度 | Train NMSE | ID NMSE | OOD NMSE | 墙钟秒 | 配置预算 | 原生搜索量 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek-llm-sr | oscillator1 | completed | — | 3.03954e-06 | 3.0393e-06 | 0.0315866 | 6054.34 | 4000 | 4000 |
| deepseek-llm-sr | oscillator2 | completed | — | 0.0013696 | 0.00136945 | 0.0164436 | 6259.49 | 4000 | 4000 |
| deepseek-llm-sr | bactgrow | completed | — | 0.106497 | 0.0932082 | 0.235256 | 5660.56 | 4000 | 4000 |
| deepseek-llm-sr | stressstrain | completed | — | 0.0649484 | 0.0719772 | 0.261016 | 5613.82 | 4000 | 4000 |
| pysr | oscillator1 | completed | 20 | 0.00862725 | 0.00862739 | 13840.8 | 20.143 | 1024 | 1024 |
| pysr | oscillator2 | completed | 14 | 0.185904 | 0.185883 | 0.444792 | 20.6849 | 1024 | 1024 |
| pysr | bactgrow | completed | 13 | 0.997459 | 0.998749 | 0.997074 | 19.6629 | 1024 | 1024 |
| pysr | stressstrain | completed | 20 | 0.346774 | 0.345286 | 1.04488 | 19.2208 | 1024 | 1024 |
| udsr | oscillator1 | completed | 29 | 9.39128e-06 | 9.39809e-06 | 0.0317683 | 14.514 | 1024 | 1024 |
| udsr | oscillator2 | completed | 47 | 0.0455433 | 0.0455378 | 1.296 | 20.1742 | 1024 | 1024 |
| udsr | bactgrow | completed | 55 | 0.591684 | 0.599306 | 74.4419 | 16.6593 | 1024 | 1024 |
| udsr | stressstrain | completed | 40 | 0.0991722 | 0.097729 | 0.620726 | 14.5527 | 1024 | 1024 |

## Baseline 最佳方程

### pysr / oscillator1

- 状态：completed；停止原因：max_evals_or_timeout_or_internal_early_stop
- 方程：`(((x + sin(x)) * (sin(0.24037415) * (0.1281608 + -0.015538612))) / -0.6908964) / (sin(sin(0.519226)) - sin(v))`

### pysr / oscillator2

- 状态：completed；停止原因：max_evals_or_timeout_or_internal_early_stop
- 方程：`sin(sin(sin(((-0.4316281 - (exp(exp(x)) - -0.4316281)) * x) - x)))`

### pysr / bactgrow

- 状态：completed；停止原因：max_evals_or_timeout_or_internal_early_stop
- 方程：`sin(sin((0.2667745 * 0.43284655) / 2.3644617)) / exp(exp(0.2667745) / b)`

### pysr / stressstrain

- 状态：completed；停止原因：max_evals_or_timeout_or_internal_early_stop
- 方程：`sin(sin(cos(temp * (0.7747309 + sin(0.70735824)))) + (-0.006866612 / (log(cos(0.7490821)) / (exp(1.3292181) * strain))))`

### udsr / oscillator1

- 状态：completed；停止原因：sample_budget_completed
- 方程：`-0.104478*x1**3 + 0.315818*x1**2*x2 - 0.644773*x1**2 - 1.07326*x1*x2**2 + 0.29593*x1*x2 - 1.37125*x1 - 0.452116*x2**3 - 0.927264*x2**2 + 0.780012*x2 + exp(x1)/sin(exp(x2)) - 1.17837`

### udsr / oscillator2

- 状态：completed；停止原因：sample_budget_completed
- 方程：`log(log(-x3 + (-x1 + x3)*(4.92903e-6*x1**3 + 0.000685686*x1**2*x2 - 0.000354515*x1**2*x3 - 0.000745887*x1**2 + 0.00729039*x1*x2**2 - 0.00354047*x1*x2*x3 - 0.0680145*x1*x2 - 0.0133707*x1*x3**2 + 0.0295921*x1*x3 + 0.0394826*x1 - 0.289856*x2**3 + 1.00113*x2**2*x3 - 0.526118*x2**2 - 0.678342*x2*x3**2 + 0.210369*x2*x3 + 2.03837*x2 + 0.402132*x3**3 + 0.740078*x3**2 - 0.666201*x3 - 0.804293) + sin(x1) - sin(1)))`

### udsr / bactgrow

- 状态：completed；停止原因：sample_budget_completed
- 方程：`-0.000118693*x1**3 - 0.00142343*x1**2*x2 - 0.000126678*x1**2*x3 + 0.000267862*x1**2*x4 + 0.004538*x1**2 - 0.000595177*x1*x2**2 + 1.65978e-6*x1*x2*x3 + 0.000215034*x1*x2*x4 + 0.0116154*x1*x2 + 8.14171e-5*x1*x3**2 + 7.59522e-5*x1*x3*x4 - 0.00171581*x1*x3 - 0.00145243*x1*x4**2 + 0.0165306*x1*x4 - 0.0673335*x1 + 0.0224726*x2**3 + 7.17352e-6*x2**2*x3 + 0.00365549*x2**2*x4 - 0.242469*x2**2 + 1.90727e-5*x2*x3**2 + 5.68873e-5*x2*x3*x4 - 0.000796247*x2*x3 - 0.00411601*x2*x4**2 + 0.0544394*x2*x4 + 0.364683*x2 + 3.67262e-6*x3**2*x4 - 6.47577e-5*x3**2 - 0.000581198*x3*x4**2 + 0.00757612*x3*x4 - 0.0201446*x3 + 0.00171148*x4**3 - 0.0264558*x4**2 + 0.237621*x4 - log(x4 + sin(x2)) + 0.658609`

### udsr / stressstrain

- 状态：completed；停止原因：sample_budget_completed
- 方程：`(3.18652*x1**3 + 1.08935*x1**2*x2 - 5.58097*x1**2 - 1.43796*x1*x2**2 + 0.0499536*x1*x2 + 2.85425*x1 + 1.05044*x2**3 - 1.89451*x2**2 + 0.516318*x2 + 0.497274)*cos(x1)`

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
