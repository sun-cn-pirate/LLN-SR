"""Build unified baseline CSV, comparison plot, and Chinese report."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llmsr.baseline_eval import PROBLEMS


PAPER_NMSE = {
    "pysr": {
        "oscillator1": (0.0009, 0.3106),
        "oscillator2": (0.0002, 0.0098),
        "bactgrow": (0.0376, 1.0141),
        "stressstrain": (0.0331, 0.1304),
    },
    "udsr": {
        "oscillator1": (0.0003, 0.0007),
        "oscillator2": (0.0032, 0.0015),
        "bactgrow": (0.3322, 5.4584),
        "stressstrain": (0.0502, 0.1761),
    },
}


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def metric(summary: dict, split: str, name: str):
    return (summary.get("metrics") or {}).get(split, {}).get(name)


def baseline_rows(root: Path, seed: int) -> list[dict]:
    rows = []
    for method in ("pysr", "udsr"):
        for problem in PROBLEMS:
            summary = read_json(root / method / problem / f"seed_{seed}" / "summary.json")
            paper_id, paper_ood = PAPER_NMSE[method][problem]
            search = summary.get("search") or {}
            budget = search.get("configured_max_evals", search.get("configured_samples"))
            actual_search = search.get("actual_native_samples", budget)
            rows.append({
                "method": method,
                "problem": problem,
                "seed": seed,
                "status": summary.get("status", "missing"),
                "best_expression": summary.get("best_expression"),
                "complexity": summary.get("complexity"),
                "train_mse": metric(summary, "train", "mse"),
                "train_nmse": metric(summary, "train", "nmse"),
                "id_mse": metric(summary, "id", "mse"),
                "id_nmse": metric(summary, "id", "nmse"),
                "ood_mse": metric(summary, "ood", "mse"),
                "ood_nmse": metric(summary, "ood", "nmse"),
                "elapsed_seconds": summary.get("elapsed_seconds"),
                "configured_search_budget": budget,
                "actual_search_quantity": actual_search,
                "stop_reason": summary.get("stop_reason"),
                "paper_id_nmse": paper_id,
                "paper_ood_nmse": paper_ood,
                "error": summary.get("error"),
            })
    return rows


def deepseek_rows(repository: Path) -> list[dict]:
    output = []
    root = repository / "results" / "deepseek-v4-flash"
    for problem in PROBLEMS:
        summary = read_json(root / problem / "summary.json")
        output.append({
            "method": "deepseek-llm-sr",
            "problem": problem,
            "seed": 1,
            "status": "completed" if summary else "missing",
            "best_expression": " ".join(
                line.strip() for line in summary.get("best_function", "").splitlines()),
            "complexity": None,
            "train_mse": metric(summary, "train", "mse"),
            "train_nmse": metric(summary, "train", "nmse"),
            "id_mse": metric(summary, "id", "mse"),
            "id_nmse": metric(summary, "id", "nmse"),
            "ood_mse": metric(summary, "ood", "mse"),
            "ood_nmse": metric(summary, "ood", "nmse"),
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "configured_search_budget": summary.get("candidates"),
            "actual_search_quantity": summary.get("candidates"),
            "stop_reason": (
                f"{summary.get('rounds')} rounds completed" if summary else None),
            "paper_id_nmse": None,
            "paper_ood_nmse": None,
            "error": None,
        })
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(path: Path, rows: list[dict]) -> None:
    methods = ("deepseek-llm-sr", "pysr", "udsr")
    colors = {"deepseek-llm-sr": "#4C78A8", "pysr": "#F58518", "udsr": "#54A24B"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    x = np.arange(len(PROBLEMS))
    width = 0.25
    for offset, method in enumerate(methods):
        selected = {(row["problem"]): row for row in rows if row["method"] == method}
        for axis, split in zip(axes, ("id", "ood")):
            values = [selected.get(problem, {}).get(f"{split}_nmse") for problem in PROBLEMS]
            plotted = [value if value is not None and value > 0 else np.nan for value in values]
            axis.bar(x + (offset - 1) * width, plotted, width, label=method, color=colors[method])
    for axis, title in zip(axes, ("ID NMSE", "OOD NMSE")):
        axis.set_yscale("log")
        axis.set_title(title)
        axis.set_xticks(x, PROBLEMS, rotation=18, ha="right")
        axis.grid(axis="y", which="both", alpha=0.25)
    axes[0].set_ylabel("NMSE = MSE / Var(y), log scale")
    axes[1].legend(fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def read_numeric_csv(path: Path, *columns: str) -> dict[str, list[float]]:
    values = {column: [] for column in columns}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                parsed = {column: float(row[column]) for column in columns}
            except (KeyError, TypeError, ValueError):
                continue
            if all(np.isfinite(value) for value in parsed.values()):
                for column, value in parsed.items():
                    values[column].append(value)
    return values


def plot_convergence(path: Path, repository: Path, results_root: Path, rows: list[dict]) -> None:
    """Compare trends on normalized native budgets, without equating search units."""
    row_index = {(row["method"], row["problem"]): row for row in rows}
    colors = {"deepseek-llm-sr": "#4C78A8", "pysr": "#F58518", "udsr": "#54A24B"}
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, problem in zip(axes.flat, PROBLEMS):
        deep_summary = read_json(repository / "results" / "deepseek-v4-flash" / problem / "summary.json")
        deep_trace = repository / "results" / "deepseek-v4-flash" / problem / "trajectory.csv"
        train = (deep_summary.get("metrics") or {}).get("train", {})
        mse, nmse = train.get("mse"), train.get("nmse")
        variance = mse / nmse if mse and nmse and nmse > 0 else None
        if deep_trace.exists() and variance and variance > 0:
            trace = read_numeric_csv(deep_trace, "candidates", "best_train_mse")
            if trace["candidates"]:
                budget = max(trace["candidates"])
                axis.plot(
                    np.asarray(trace["candidates"]) / budget,
                    np.asarray(trace["best_train_mse"]) / variance,
                    label="DeepSeek LLM-SR",
                    color=colors["deepseek-llm-sr"],
                    linewidth=1.7,
                )

        native_files = [
            item for item in (results_root / "udsr" / problem / "seed_1" / "raw").glob("*/dso_*.csv")
            if not item.name.endswith(("_all_info.csv", "_hof.csv", "_pf.csv"))
        ]
        if len(native_files) == 1:
            trace = read_numeric_csv(native_files[0], "nevals", "r_best")
            nevals = np.asarray(trace["nevals"])
            rewards = np.asarray(trace["r_best"])
            valid = (nevals > 0) & (rewards > 0)
            if np.any(valid):
                # DSO's regression reward is 1 / (1 + sqrt(NMSE)).
                axis.plot(
                    nevals[valid] / np.max(nevals[valid]),
                    np.square(1.0 / rewards[valid] - 1.0),
                    label="uDSR",
                    color=colors["udsr"],
                    linewidth=1.4,
                )

        pysr_nmse = row_index.get(("pysr", problem), {}).get("train_nmse")
        if pysr_nmse is not None and pysr_nmse > 0:
            axis.scatter(
                [1.0], [pysr_nmse], marker="D", s=40,
                label="PySR (final only)", color=colors["pysr"], zorder=5,
            )
        axis.set_title(problem)
        axis.set_yscale("log")
        axis.set_xlim(0, 1.02)
        axis.grid(which="both", alpha=0.22)
        axis.set_xlabel("Fraction of each method's native search budget")
        axis.set_ylabel("Best training NMSE")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3, fontsize=9)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_report(path: Path, rows: list[dict], root: Path) -> None:
    baselines = [row for row in rows if row["method"] in ("pysr", "udsr")]
    lines = [
        "# LLM-SR × PySR/uDSR 四基准初步对照",
        "",
        "本报告是固定随机种子 1 的单次趋势对照，不代表统计显著，也不宣称严格复现论文 Table 1。搜索期间仅使用训练集；方程按训练误差选定并冻结后，才计算 ID/OOD 指标。统一采用 `NMSE = MSE / Var(y)`。",
        "",
        "## 本地结果",
        "",
        "| 方法 | 问题 | 状态 | 复杂度 | Train NMSE | ID NMSE | OOD NMSE | 墙钟秒 | 配置预算 | 记录搜索量/上限 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append("| {method} | {problem} | {status} | {complexity} | {train_nmse} | {id_nmse} | {ood_nmse} | {elapsed_seconds} | {configured_search_budget} | {actual_search_quantity} |".format(
            **{key: fmt(value) for key, value in row.items()}
        ))
    lines.extend([
        "",
        "## 运行环境",
        "",
        "- PySR：Python 3.11.15、PySR 0.18.4、Julia 1.12.6、SymbolicRegression.jl 0.24.4、NumPy 1.26.4。",
        "- uDSR：官方 DSO v3.0.0（commit `2069d4e`）、Python 3.7.16、TensorFlow 1.14.0 CPU、NumPy 1.19.5。",
        "- 主机：Linux x86_64、14 个逻辑 CPU；每个 benchmark 限制 3 个 CPU 核，四项并行。",
        "",
        "## 初步观察",
        "",
        "- 没有一种方法在四项 OOD 上全面占优：uDSR 在 oscillator1 最好，DeepSeek LLM-SR 在 oscillator2、bactgrow 和 stressstrain 最好。",
        "- uDSR 的 oscillator1 训练/ID 拟合最强；bactgrow 的 OOD NMSE 却达到 9.399，说明单次训练拟合优势不能直接外推为 OOD 优势。",
        "- 这些结论只描述本次 seed 1；不能替代多随机种子统计。",
        "",
        "## Baseline 最佳方程",
        "",
    ])
    for row in baselines:
        lines.extend([
            f"### {row['method']} / {row['problem']}",
            "",
            f"- 状态：{row['status']}；停止原因：{fmt(row['stop_reason'])}",
            f"- 方程：`{str(row['best_expression']).replace('`', '')}`" if row["best_expression"] else f"- 失败信息：{fmt(row['error'])}",
            "",
        ])
    lines.extend([
        "## 论文公开值的非严格对照",
        "",
        "论文 baseline 使用约 200 万次搜索，并报告 5 次运行中的最好值；这里是约等墙钟、单随机种子、每项最多 80 万搜索量的本地运行，因此不能把差异归因于算法本身。",
        "",
        "| 方法 | 问题 | 论文 ID NMSE | 论文 OOD NMSE |",
        "|---|---|---:|---:|",
    ])
    for row in baselines:
        lines.append(f"| {row['method']} | {row['problem']} | {fmt(row['paper_id_nmse'])} | {fmt(row['paper_ood_nmse'])} |")
    lines.extend([
        "",
        "## 解释限制",
        "",
        "- LLM-SR 的 2500 轮/10000 个 LLM 候选、PySR 的表达式评估数和 uDSR 的采样表达式数不是同一种计算单位。收敛图横轴只表示各方法自身预算完成比例，不能解释为等计算量。",
        "- uDSR 的 801,328 是原生累计 `nevals`；PySR 0.18.4 未在结果对象中暴露最终评估计数，表中 800,000 对 PySR 表示传入的 `max_evals` 上限，不声称精确实际值。",
        "- uDSR 曲线由原生每轮 `r_best` 按其 `1/(1+sqrt(NMSE))` 定义还原；PySR 0.18.4 未保留完整原生评估轨迹，因此只标最终点，不把原生 `iteration` 直接对齐。",
        "- uDSR 使用官方 DSO v3.0.0 的 TensorFlow 1.x CPU 路径；若环境不兼容，失败状态和日志保留在结果目录，不用其他重构版替代。",
        "- 测试集预测非法时保留失败，不回退选择另一条方程。",
        "",
        "![最终 ID/OOD 对照](comparison_metrics.png)",
        "",
        "![训练误差趋势（归一化原生预算）](convergence_trajectories.png)",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("results/baselines"))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.results_root.mkdir(parents=True, exist_ok=True)
    repository = Path(__file__).resolve().parent
    rows = deepseek_rows(repository) + baseline_rows(args.results_root, args.seed)
    write_csv(args.results_root / "summary.csv", rows)
    plot_comparison(args.results_root / "comparison_metrics.png", rows)
    plot_convergence(args.results_root / "convergence_trajectories.png", repository, args.results_root, rows)
    write_report(args.results_root / "REPORT.zh-CN.md", rows, args.results_root)


if __name__ == "__main__":
    main()
