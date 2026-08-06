# PySR/uDSR baseline reproduction

This branch adds a single-seed, four-problem comparison against the existing
DeepSeek LLM-SR run. It is a trend check, not a statistically significant
reproduction of the paper's five-run baseline.

## Sources and environments

Resolved source commits and package versions are recorded in
`baseline_sources.json`, `locks/`, and the two `environment-*.yml` files.
Create the isolated environments with:

```bash
conda env create -f environment-pysr.yml
conda env create -f environment-udsr.yml
git clone --branch v3.0.0 https://github.com/dso-org/deep-symbolic-optimization.git external/deep-symbolic-optimization
git -C external/deep-symbolic-optimization apply ../../patches/dso-v3.0.0-gp-core-limit.patch
```

The uDSR patch only exposes the existing GP evaluator pool size so every task
can be restricted to three CPU processes. It does not change rewards,
operators, sampling, or selection. TensorFlow 1.14 runs on CPU; CUDA is
disabled for compatibility with the host GPU.

## Run and resume

First validate both environments with the short smoke run:

```bash
python run_baselines.py --methods pysr,udsr --smoke --resume
```

The formal command is:

```bash
python run_baselines.py \
  --methods pysr,udsr \
  --problems oscillator1,oscillator2,bactgrow,stressstrain \
  --seed 1 \
  --timeout-seconds 6000 \
  --pysr-evals 800000 \
  --udsr-samples 800000 \
  --cpus-per-task 3 \
  --resume
```

Methods run sequentially; the four problems within each method run in
parallel and fail independently. `--resume` skips completed tasks and lets
PySR reuse its native warm-start file. Results and logs are written beneath
`results/baselines/`.

Regenerate the unified CSV, figures, and Chinese report with:

```bash
conda run -n llmsr-pysr python summarize_baselines.py
```

See `results/baselines/REPORT.zh-CN.md` for equations, frozen Train/ID/OOD
evaluation, timing, figures, and interpretation limits.
