# LLM-SR × PySR/uDSR 四基准初步对照

本报告是固定随机种子 1 的单次趋势对照，不代表统计显著，也不宣称严格复现论文 Table 1。搜索期间仅使用训练集；方程按训练误差选定并冻结后，才计算 ID/OOD 指标。统一采用 `NMSE = MSE / Var(y)`。

## 本地结果

| 方法 | 问题 | 状态 | 复杂度 | Train NMSE | ID NMSE | OOD NMSE | 墙钟秒 | 配置预算 | 记录搜索量/上限 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek-llm-sr | oscillator1 | completed | — | 2.00915e-06 | 2.00937e-06 | 0.0317546 | 16125.5 | 10000 | 10000 |
| deepseek-llm-sr | oscillator2 | completed | — | 6.56393e-07 | 6.57027e-07 | 7.34518e-05 | 16822.5 | 10000 | 10000 |
| deepseek-llm-sr | bactgrow | completed | — | 0.106348 | 0.0960092 | 0.219742 | 15129.5 | 10000 | 10000 |
| deepseek-llm-sr | stressstrain | completed | — | 0.0582587 | 0.0667452 | 0.327362 | 14897 | 10000 | 10000 |
| pysr | oscillator1 | completed | 19 | 0.0032215 | 0.00322187 | 0.0812563 | 85.2101 | 800000 | 800000 |
| pysr | oscillator2 | completed | 18 | 0.00080284 | 0.000802995 | 0.311753 | 90.942 | 800000 | 800000 |
| pysr | bactgrow | completed | 18 | 0.526513 | 0.546057 | 1.41346 | 75.3961 | 800000 | 800000 |
| pysr | stressstrain | completed | 19 | 0.130875 | 0.133348 | 0.62596 | 50.7629 | 800000 | 800000 |
| udsr | oscillator1 | completed | 33 | 1.23971e-07 | 1.2398e-07 | 0.0120313 | 1318.99 | 800000 | 801328 |
| udsr | oscillator2 | completed | 45 | 0.000513526 | 0.000513505 | 0.679644 | 2245.81 | 800000 | 801328 |
| udsr | bactgrow | completed | 67 | 0.394335 | 0.418438 | 9.39932 | 1357.42 | 800000 | 801328 |
| udsr | stressstrain | completed | 40 | 0.0630985 | 0.0610697 | 0.346267 | 1172.78 | 800000 | 801328 |

## 运行环境

- PySR：Python 3.11.15、PySR 0.18.4、Julia 1.12.6、SymbolicRegression.jl 0.24.4、NumPy 1.26.4。
- uDSR：官方 DSO v3.0.0（commit `2069d4e`）、Python 3.7.16、TensorFlow 1.14.0 CPU、NumPy 1.19.5。
- 主机：Linux x86_64、14 个逻辑 CPU；每个 benchmark 限制 3 个 CPU 核，四项并行。

## 初步观察

- 没有一种方法在四项 OOD 上全面占优：uDSR 在 oscillator1 最好，DeepSeek LLM-SR 在 oscillator2、bactgrow 和 stressstrain 最好。
- uDSR 的 oscillator1 训练/ID 拟合最强；bactgrow 的 OOD NMSE 却达到 9.399，说明单次训练拟合优势不能直接外推为 OOD 优势。
- 这些结论只描述本次 seed 1；不能替代多随机种子统计。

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

- 状态：completed；停止原因：sample_budget_completed
- 方程：`(0.108636*x1**3 - 0.0306461*x1**2*x2 - 0.00826755*x1**2 - 0.298706*x1*x2**2 - 0.505604*x1*x2 - 0.161774*x1 - 0.50421*x2**3 - 0.0516137*x2**2 + 0.00829328*x2 + 0.00228821)/sin(x2 + 1)`

### udsr / oscillator2

- 状态：completed；停止原因：sample_budget_completed
- 方程：`-1.97818e-5*x1**3 - 0.00264963*x1**2*x2 - 0.00104263*x1**2*x3 + 0.00250406*x1**2 + 0.0343946*x1*x2**2 - 0.044043*x1*x2*x3 + 0.23325*x1*x2 + 0.0266134*x1*x3**2 + 0.0765798*x1*x3 - 0.113096*x1 + 7.1423*x2**3 + 0.686277*x2**2*x3 - 3.29157*x2**2 + 2.84749*x2*x3**2 + 0.601222*x2*x3 - 10.1296*x2 - 0.473441*x3**3 - 0.893255*x3**2 - 1.35537*x3 + log(log(x1*exp(sin(x1)) + x2)) + 0.485739`

### udsr / bactgrow

- 状态：completed；停止原因：sample_budget_completed
- 方程：`x2*(1.79076e-5*x1**3 + 4.95752e-5*x1**2*x2 + 5.15937e-6*x1**2*x3 + 6.27091e-5*x1**2*x4 - 0.000952653*x1**2 + 9.34458e-5*x1*x2**2 - 0.000121957*x1*x2*x3 + 2.97749e-5*x1*x2*x4 + 0.000510827*x1*x2 + 2.43095e-5*x1*x3**2 - 1.32735e-5*x1*x3*x4 - 0.000149008*x1*x3 - 0.000406507*x1*x4**2 + 0.00529389*x1*x4 - 0.013135*x1 - 0.000258794*x2**3 + 9.92541e-5*x2**2*x3 - 1.78918e-6*x2**2*x4 + 0.000718032*x2**2 - 2.02032e-5*x2*x3**2 + 2.07881e-5*x2*x3*x4 + 0.00014187*x2*x3 + 0.000280883*x2*x4**2 - 0.00433533*x2*x4 + 0.0110555*x2 - 2.17135e-6*x3**2*x4 + 7.65742e-5*x3**2 - 0.00012554*x3*x4**2 + 0.00177317*x3*x4 - 0.00706159*x3 + 0.000126346*x4**3 - 0.000808989*x4**2 - 0.00752266*x4 + 0.0449846)*exp(sin(x4 + exp(exp(-x2 - x3 + (-x1 + x4)/x2))/x1))`

### udsr / stressstrain

- 状态：completed；停止原因：sample_budget_completed
- 方程：`-x2 + (11.5775*x1**3 + 9.66632*x1**2*x2 - 35.9244*x1**2 + 5.95504*x1*x2**2 - 19.2388*x1*x2 + 27.6289*x1 + 1.67433*x2**3 - 3.93794*x2**2 + 3.62908*x2 - 0.0722702)*sin(exp((x1 + x1/(-x1 + exp(x2)))*log(x1**2)))`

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

- LLM-SR 的 2500 轮/10000 个 LLM 候选、PySR 的表达式评估数和 uDSR 的采样表达式数不是同一种计算单位。收敛图横轴只表示各方法自身预算完成比例，不能解释为等计算量。
- uDSR 的 801,328 是原生累计 `nevals`；PySR 0.18.4 未在结果对象中暴露最终评估计数，表中 800,000 对 PySR 表示传入的 `max_evals` 上限，不声称精确实际值。
- uDSR 曲线由原生每轮 `r_best` 按其 `1/(1+sqrt(NMSE))` 定义还原；PySR 0.18.4 未保留完整原生评估轨迹，因此只标最终点，不把原生 `iteration` 直接对齐。
- uDSR 使用官方 DSO v3.0.0 的 TensorFlow 1.x CPU 路径；若环境不兼容，失败状态和日志保留在结果目录，不用其他重构版替代。
- 测试集预测非法时保留失败，不回退选择另一条方程。

![最终 ID/OOD 对照](comparison_metrics.png)

![训练误差趋势（归一化原生预算）](convergence_trajectories.png)
