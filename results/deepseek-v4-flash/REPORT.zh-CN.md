# LLM-SR × DeepSeek 初步趋势复现报告

本实验为单次随机运行，不代表统计显著结果，也不构成论文严格数值复现。
四项均从原有 1000 轮检查点继续搜索到 2500 轮；短暂 API 故障均通过检查点恢复。
NMSE 定义为 `MSE / Var(y)`；最佳方程仅在训练集拟合参数，ID/OOD 使用冻结参数。

## 汇总

| Benchmark | 轮数 | 合法率 | 1000→2500 Train MSE 改善 | Train NMSE | ID NMSE | OOD NMSE | 估算费用(USD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| oscillator1 | 2500 | 26.63% | 33.90% | 2.00915e-06 | 2.00937e-06 | 0.0317546 | 2.3774 |
| oscillator2 | 2500 | 27.34% | 99.95% | 6.56393e-07 | 6.57027e-07 | 7.34518e-05 | 2.3519 |
| bactgrow | 2500 | 11.48% | 0.14% | 0.106348 | 0.0960092 | 0.219742 | 2.0352 |
| stressstrain | 2500 | 4.32% | 10.30% | 0.0582587 | 0.0667452 | 0.327362 | 1.8822 |

总估算费用：`$8.6467` USD。

## 最佳方程

### oscillator1

自适应判断：`extended: forced_max_rounds_by_user`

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
    """Mathematical function for acceleration in a damped nonlinear oscillator

    Physical model: a = -k*x - c*v - α*x³ - β*v³ + F₀*sin(ω*x) + D₀*x*v

    Args:
        x: Position observations
        v: Velocity observations
        params: Array of parameters [k, c, α, β, F₀, ω, D₀]

    Returns:
        Acceleration values
    """
    # Linear spring force (restoring force)
    spring_linear = -params[0] * x

    # Linear damping (viscous friction)
    damping_linear = -params[1] * v

    # Cubic nonlinearity (Duffing-type term)
    spring_cubic = -params[2] * x**3

    # Nonlinear damping (velocity-dependent drag)
    damping_cubic = -params[3] * v**3

    # External driving force - sinusoidal in position
    # This represents a spatially-periodic forcing field
    driving_force = params[4] * np.sin(params[5] * x)

    # Position-velocity coupling term (represents magnetic or electromagnetic effects)
    coupling = params[6] * x * v

    return spring_linear + damping_linear + spring_cubic + damping_cubic + driving_force + coupling
```

优化参数：`[0.8190338697666093, 0.0003079317093236495, -0.1956262524206606, 0.49287769782460417, 0.9608314524335568, 0.6455124542013173, -0.5000430401750426, 1.0, 1.0, 1.0]`

论文非严格对照：Mixtral ID/OOD = 7.89e-08/0.0002；GPT-3.5 ID/OOD = 4.65e-07/0.0005。

### oscillator2

自适应判断：`extended: forced_max_rounds_by_user`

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
    """Improved version of `equation_v1`."""
    # Driving force: F₀*sin(ωt) + F₁*cos(ωt) allows arbitrary phase
    driving = params[0] * np.sin(params[1] * t) + params[2] * np.cos(params[1] * t)

    # Linear restoring force (spring constant)
    restoring_linear = -params[3] * x

    # Linear damping
    damping_linear = -params[4] * v

    # Cubic nonlinearity (Duffing term)
    nonlinear_cubic = -params[5] * x**3

    # Cubic velocity damping (Rayleigh term)
    damping_cubic = -params[6] * v**3

    # Cross-coupling term (velocity-dependent spring)
    cross_term = -params[7] * x * v

    # Quadratic nonlinearity
    quadratic_term = -params[8] * x**2

    # Constant offset
    constant = params[9]

    return driving + restoring_linear + damping_linear + nonlinear_cubic + damping_cubic + cross_term + quadratic_term + constant
```

优化参数：`[0.30014202922552957, 1.0000411878957731, -0.0005327205136486302, 4.993161374487764, 0.00047653998451106696, 1.0071321968857214, 0.49198198429378087, 0.9991691037309546, 2.510564894627388, 0.00011093872449028696]`

论文非严格对照：Mixtral ID/OOD = 0.003/0.0291；GPT-3.5 ID/OOD = 2.12e-07/3.81e-05。

### bactgrow

自适应判断：`extended: forced_max_rounds_by_user`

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
    """Improved version with realistic biological growth model.

    Structure:
    - Logistic growth with carrying capacity
    - Monod substrate kinetics
    - Temperature response with optimal temperature
    - pH response with optimal pH
    - All factors multiplied together
    """

    # Logistic growth term for population density
    # params[0] = maximum growth rate
    # params[1] = carrying capacity
    logistic_term = params[0] * b / (1 + b/params[1])

    # Monod kinetics for substrate
    # params[2] = half-saturation constant
    substrate_term = s / (params[2] + s)

    # Temperature response (optimal ~37°C for E. coli)
    # params[3] = temperature sensitivity (width of Gaussian)
    temp_opt = 37.0
    temp_term = np.exp(-((temp - temp_opt) ** 2) / (2 * params[3] ** 2))

    # pH response (optimal ~7.0 for E. coli)
    # params[4] = pH sensitivity (width of Gaussian)
    pH_opt = 7.0
    pH_term = np.exp(-((pH - pH_opt) ** 2) / (2 * params[4] ** 2))

    # Combined multiplicative model
    growth_rate = logistic_term * substrate_term * temp_term * pH_term

    return growth_rate
```

优化参数：`[0.39190152930027156, 40.70840007140759, 1.1580719133479105, 4.850713951788952, 0.841809388790907, 1.0, 1.0, 1.0, 1.0, 1.0]`

论文非严格对照：Mixtral ID/OOD = 0.0026/0.0037；GPT-3.5 ID/OOD = 0.0214/0.0264。

### stressstrain

自适应判断：`extended: forced_max_rounds_by_user`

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
    """Improved version of `equation_v2` with better physical modeling."""

    # Parameters:
    # params[0]: Young's modulus at reference temperature (GPa)
    # params[1]: Temperature coefficient for modulus (1/K)
    # params[2]: Reference temperature (K)
    # params[3]: Yield stress at reference temperature (MPa)
    # params[4]: Temperature coefficient for yield stress (1/K)
    # params[5]: Strain hardening exponent
    # params[6]: Strength coefficient

    # Temperature-dependent Young's modulus
    E = params[0] * (1 - params[1] * (temp - params[2]))

    # Temperature-dependent yield stress
    yield_stress = params[3] * (1 - params[4] * (temp - params[2]))

    # Calculate yield strain
    yield_strain = yield_stress / E

    # Elastic stress (Hooke's law)
    elastic_stress = E * strain

    # Plastic stress using Ramberg-Osgood type relationship
    # This provides a smooth transition between elastic and plastic regions
    plastic_stress = yield_stress * (1 + params[6] * np.maximum(0, strain - yield_strain))**params[5]

    # Combine using smooth approximation of minimum function
    # Using the harmonic mean approach for smooth transition
    stress = elastic_stress * plastic_stress / (elastic_stress + plastic_stress + 1e-10)

    # Ensure physical validity
    stress = np.maximum(stress, 0)

    return stress
```

优化参数：`[149.14535311922626, -0.6262291918837776, 1.2544921734883592, 0.0013114752671741939, 1225.7087190370387, -0.0823656066711557, 4439.867550872176, 1.0, 1.0, 1.0]`

论文非严格对照：Mixtral ID/OOD = 0.0162/0.0946；GPT-3.5 ID/OOD = 0.021/0.0516。
