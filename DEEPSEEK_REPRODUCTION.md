# DeepSeek API 初步复现说明

本分支使用 DeepSeek 的 OpenAI 兼容 API 在四个公开 benchmark 上运行 LLM-SR。当前结果是固定随机种子的单次趋势验证，不代表统计显著结果，也不宣称严格复现论文数值。

## 环境与密钥

创建独立环境：

```bash
conda env create -f environment-api.yml
```

默认从 `/root/.config/llm-sr/deepseek_api_key` 读取密钥。文件权限必须为 `600`；程序仅把密钥注入子进程环境，不打印密钥，也不把密钥写入结果或 Git。

## 运行与恢复

在仓库根目录执行：

```bash
conda run -n llmsr-deepseek python run_deepseek_experiment.py --max-rounds 2500
```

命令会并行启动 `oscillator1`、`oscillator2`、`bactgrow` 和 `stressstrain`。每项运行 2500 轮、每轮 4 个候选；单项内部最多并行 4 个 API 请求，四项总并发最多为 16。已有较小轮数的检查点会原位扩展，不重新开始搜索。

搜索状态每轮原子保存，每 25 轮保留一个里程碑检查点。进程中断后重新执行同一命令会从 `results/deepseek-v4-flash/<benchmark>/checkpoints/latest.pkl` 恢复，并复用中断前已经完成的待处理 API 响应。

关键运行参数如下：

- 模型：`deepseek-v4-flash`，关闭思考模式；
- temperature：`0.8`，最大输出：`512` tokens；
- 10 个 islands、2 个历史示例、最多 10 个拟合参数；
- 单候选求值超时 30 秒；API 超时 120 秒；
- 429、5xx 和网络错误最多指数退避重试 5 次；401/402 会停止整批任务；
- 每项累计墙钟保护 14 小时。

只重新生成评估汇总、曲线和中文报告时执行：

```bash
conda run -n llmsr-deepseek python summarize_results.py \
  --results-root results/deepseek-v4-flash
```

## 结果结构

- `samples/`：初始程序与全部 10000 个正式候选，包含代码、合法性、误差、耗时、token 和 island 来源；
- `checkpoints/`：可恢复状态、随机状态和每 25 轮里程碑；
- `summary.json` 与 `trajectory.csv`：单项评估及收敛轨迹；
- `summary.csv`：四项合并指标；
- `search_trajectories.png`：最佳训练 MSE 收敛曲线；
- `REPORT.zh-CN.md`：最佳方程、Train/ID/OOD NMSE、合法候选率、耗时、token 和估算费用。

评估时只在训练集上用 BFGS 拟合最佳骨架的参数，随后冻结参数计算 ID/OOD 指标。这里使用 `NMSE = MSE / Var(y)`；论文公开代码没有明确给出完全相同的归一化公式，因此报告中的论文结果只作非严格对照。
