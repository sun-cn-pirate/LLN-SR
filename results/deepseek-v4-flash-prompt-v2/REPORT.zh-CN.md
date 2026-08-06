# LLM-SR × DeepSeek 简洁提示词复现报告

本实验固定随机种子 1，仅用于初步趋势验证，不宣称统计显著或严格复现论文数值。
搜索只使用训练集；最佳方程参数冻结后计算 ID/OOD。NMSE 定义为 `MSE / Var(y)`。

## 汇总

| Benchmark | 合法率 | 初始截断率 | 最终截断率 | 修复率 | ID NMSE | OOD NMSE | 旧版 OOD | API请求 | 费用(USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| oscillator1 | 99.84% | 0.00% | 0.00% | 0.09% | 3.87883e-08 | 0.000186411 | 0.0317546 | 10010 | 0.5659 |
| oscillator2 | 99.71% | 0.00% | 0.00% | 0.11% | 4.7404e-10 | 1.40633e-06 | 7.34518e-05 | 10012 | 0.5500 |
| bactgrow | 99.24% | 0.00% | 0.00% | 0.54% | 0.0922124 | 0.228257 | 0.219742 | 10055 | 0.6670 |
| stressstrain | 97.65% | 0.00% | 0.00% | 0.15% | 0.0165041 | 0.0982168 | 0.327362 | 10016 | 0.7701 |

总估算费用：`$2.5529` USD。

## 最佳方程

### oscillator1

```python
def equation(x: np.ndarray, v: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for acceleration in a damped nonlinear oscillator

    Args:
        x: A numpy array representing observations of current position.
        v: A numpy array representing observations of velocity.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing acceleration as the result of applying the mathematical function to the inputs.
    """
    dv = params[0] * np.sin(params[1] * x) * np.cos(params[2] * v) + params[3] * v + params[4] * np.sin(params[5] * x) * np.cos(params[6] * v) + params[7] * x * v + params[8] * v**3 + params[9] * np.sin(params[1] * x) * v
    return dv
```

优化参数：`[0.2730317666471387, 0.13466135575593607, 1.2608204125452782, -3.811288981912965e-07, -0.11533142088125414, 2.0508198967279805, 0.4683251243293469, -0.6489044147646313, -0.5001523894911054, 1.108133102814116]`

### oscillator2

```python
def equation(t: np.ndarray, x: np.ndarray, v: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for acceleration in a damped nonlinear oscillator

    Args:
        t: A numpy array representing time.
        x: A numpy array representing observations of current position.
        v: A numpy array representing observations of velocity.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing acceleration as the result of applying the mathematical function to the inputs.
    """
    dv = params[0] * x + params[1] * v + params[2] * np.sin(params[3] * t + params[4]) + params[5] * x**3 + params[6] * v**3 + params[7] * x * v + params[8] * x**2 + params[9] * v**2
    return dv
```

优化参数：`[-5.000083046136996, -4.370486031987132e-06, -0.2999994783065499, 0.9999986559424189, 3.141657745826243, -0.6209113010822526, -0.5000395623252541, -0.9999788169517047, -2.502560604496129, 0.00010021226374561683]`

### bactgrow

```python
def equation(b: np.ndarray, s: np.ndarray, temp: np.ndarray, pH: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for bacterial growth rate

    Args:
        b: A numpy array representing observations of population density of the bacterial species.
        s: A numpy array representing observations of substrate concentration.
        temp: A numpy array representing observations of temperature.
        pH: A numpy array representing observations of pH level.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing bacterial growth rate as the result of applying the mathematical function to the inputs.
    """
    return params[0] * (b ** params[1]) * (s / (params[2] + s)) * np.exp(-params[3] * (temp - 37.0) ** 2) * np.exp(-params[4] * (pH - 7.0) ** 2) + params[5] * np.exp(-params[6] * b) + params[7] * np.sin(params[8] * temp) + params[9]
```

优化参数：`[0.37312489911413527, 0.9666539150740103, 1.1324001081262105, 0.021389245291171817, 0.7066077232504683, -0.36406066869511, 4.312932493775503, 0.010418699793872627, 0.7767805623300819, 0.001508536365111617]`

### stressstrain

```python
def equation(strain: np.ndarray, temp: np.ndarray, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for stress in Aluminium rod

    Args:
        strain: A numpy array representing observations of strain.
        temp: A numpy array representing observations of temperature.
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing stress as the result of applying the mathematical function to the inputs.
    """
    yield_strain = params[0] / (1 + params[1] * temp + params[2] * temp**2)
    E = params[3] * (1 + params[4] * temp + params[5] * temp**2)
    n = params[6] + params[7] * temp
    K = params[8] + params[9] * temp
    stress = np.where(strain <= yield_strain, E * strain, E * yield_strain + K * (strain - yield_strain)**n)
    return stress
```

优化参数：`[0.025871822882106012, 0.2204544467474193, 1.1696001433265417, 32.25248257647262, 1.0191614284821602, -1.241985753716487, 3.763444031666172, -1.5340496027804322, -0.030093680946615152, -0.36648945242126035]`
