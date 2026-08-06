# LLM-SR × DeepSeek 初步趋势复现报告

本实验为单次随机运行，不代表统计显著结果，也不构成论文严格数值复现。
NMSE 定义为 `MSE / Var(y)`；最佳方程仅在训练集拟合参数，ID/OOD 使用冻结参数。

## 汇总

| Benchmark | 轮数 | 合法率 | Train NMSE | ID NMSE | OOD NMSE | 估算费用(USD) |
|---|---:|---:|---:|---:|---:|---:|
| oscillator1 | 1000 | 30.90% | 3.03954e-06 | 3.0393e-06 | 0.0315866 | 0.9350 |
| oscillator2 | 1000 | 29.90% | 0.0013696 | 0.00136945 | 0.0164436 | 0.9331 |
| bactgrow | 1000 | 14.37% | 0.106497 | 0.0932082 | 0.235256 | 0.8264 |
| stressstrain | 1000 | 4.92% | 0.0649484 | 0.0719772 | 0.261016 | 0.7833 |

总估算费用：`$3.4778` USD。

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

    Physical model: a = F₀ + c₁·v + c₂·v³ + k₁·x + k₂·x³ + λ·x·v

    Args:
        x: Position observations
        v: Velocity observations
        params: Array of [F₀, c₁, c₂, k₁, k₂, λ]

    Returns:
        Acceleration array
    """
    # params[0]: constant driving force (F₀)
    # params[1]: linear damping coefficient (c₁) - dissipative force
    # params[2]: nonlinear damping coefficient (c₂) - for v³ term (van der Pol type)
    # params[3]: linear spring constant (k₁) - Hooke's law
    # params[4]: nonlinear stiffness (k₂) - for x³ term (Duffing oscillator)
    # params[5]: coupling coefficient (λ) - for x·v term (gyroscopic/Coriolis type)

    return (params[0] +                    # constant driving force
            params[1] * v +                # linear damping
            params[2] * v**3 +             # nonlinear damping (van der Pol)
            params[3] * x +                # linear restoring force
            params[4] * x**3 +             # nonlinear restoring force (Duffing)
            params[5] * x * v)             # coupling term
```

优化参数：`[5.253133224630721e-05, 0.0010744538828817538, -0.5249677610791106, -0.19898215255427462, 0.1536071431180415, -0.49986351800832574, 1.0, 1.0, 1.0, 1.0]`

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
    # params[0]: linear damping coefficient (δ)
    # params[1]: linear spring constant (α)
    # params[2]: nonlinear cubic coefficient (β)
    # params[3]: driving force amplitude (F0)
    # params[4]: driving frequency (ω)
    # params[5]: phase shift in driving force
    # params[6]: constant offset
    # params[7]: velocity-dependent nonlinearity (quadratic)
    # params[8]: x² term (asymmetric potential)
    # params[9]: fifth-order nonlinearity

    # Standard Duffing oscillator terms
    dv = (-params[0] * v
          - params[1] * x
          - params[2] * x**3
          + params[3] * np.cos(params[4] * t + params[5])
          + params[6]
          + params[7] * v**2
          + params[8] * x**2
          - params[9] * x**5)

    return dv
```

优化参数：`[0.029107184142723865, 5.003625066249029, 1.0364455244336572, 0.29865500274055456, 0.9986233072618035, -20.36973549601892, -0.004606205130395063, 0.066289275451266, -2.2163789250709423, 1.0270342891822795]`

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
    """Mathematical function for E. coli bacterial growth rate

    Combines:
    - Logistic growth for population density
    - Monod kinetics for substrate limitation
    - Gaussian temperature response (optimal ~37°C)
    - Gaussian pH response (optimal ~7)

    All factors are multiplicative since they represent independent constraints.
    """

    # Logistic growth term: limits growth as population approaches carrying capacity
    # params[0] = intrinsic growth rate, params[1] = carrying capacity
    logistic = params[0] * b * (1 - b / params[1])

    # Monod kinetics: substrate limitation with saturation
    # params[2] = half-saturation constant for substrate
    monod = s / (params[2] + s)

    # Temperature response (Gaussian, optimal at 37°C)
    # params[3] = temperature sensitivity (width of optimal range)
    temp_opt = 37.0
    temp_resp = np.exp(-((temp - temp_opt) ** 2) / (2 * params[3] ** 2))

    # pH response (Gaussian, optimal at 7)
    # params[4] = pH sensitivity
    pH_opt = 7.0
    pH_resp = np.exp(-((pH - pH_opt) ** 2) / (2 * params[4] ** 2))

    # Combine all factors multiplicatively
    growth_rate = logistic * monod * temp_resp * pH_resp

    return growth_rate
```

优化参数：`[0.3566516074581543, -5986.802105225296, 1.1342134195080062, 4.85179121934769, 0.8439369988251801, 1.0, 1.0, 1.0, 1.0, 1.0]`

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
    """Improved version of `equation_v1` with better temperature dependence and smooth transition."""

    # Temperature-dependent Young's modulus (linear decrease with temperature)
    # E = E0 * (1 - alpha * (T - T_ref))
    E = params[0] * (1 - params[1] * (temp - params[2]))

    # Yield stress (also temperature dependent with similar form)
    yield_stress = params[3] * (1 - params[4] * (temp - params[2]))

    # Elastic strain threshold (strain at yield point)
    yield_strain = yield_stress / E

    # Plastic hardening parameters
    n = params[5]  # strain hardening exponent
    K = params[6]  # hardening coefficient

    # Elastic region: linear stress-strain relationship
    elastic_stress = E * strain

    # Plastic region: power-law hardening with offset
    # Using the form: σ = σ_y + K(ε - ε_y)^n
    plastic_stress = yield_stress + K * np.maximum(0, strain - yield_strain)**n

    # Smooth transition between elastic and plastic regions
    # Use a smooth min function to avoid sharp discontinuity
    stress = np.where(strain <= yield_strain,
                     elastic_stress,
                     plastic_stress)

    # Ensure no negative stress for positive strain
    stress = np.maximum(0, stress)

    # Handle temperature extremes to prevent division by zero or negative values
    E = np.maximum(E, params[7])  # minimum modulus
    yield_stress = np.maximum(yield_stress, params[8])  # minimum yield stress

    return stress
```

优化参数：`[45.671487421018284, -0.19968404428525638, 1.3512696586656354, 0.002311045036855406, 331.1570912268023, 3.023798154916883, -0.204743607004471, 1.0, 1.0, 1.0]`

论文非严格对照：Mixtral ID/OOD = 0.0162/0.0946；GPT-3.5 ID/OOD = 0.021/0.0516。
