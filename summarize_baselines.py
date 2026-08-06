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
            "best_expression": summary.get("best_function"),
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
            "stop_reason": "1000 rounds completed" if summary else None,
            "paper_id_nmse": None,
            "paper_ood_nmse": None,
            "error": None,
        })
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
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
        "| 方法 | 问题 | 状态 | 复杂度 | Train NMSE | ID NMSE | OOD NMSE | 墙钟秒 | 配置预算 | 原生搜索量 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append("| {method} | {problem} | {status} | {complexity} | {train_nmse} | {id_nmse} | {ood_nmse} | {elapsed_seconds} | {configured_search_budget} | {actual_search_quantity} |".format(
            **{key: fmt(value) for key, value in row.items()}
        ))
    lines.extend([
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
        "- LLM-SR 的 1000 轮/4000 个 LLM 候选、PySR 的表达式评估数和 uDSR 的采样表达式数不是同一种计算单位；图表只比较最终冻结方程的指标。",
        "- PySR 与 uDSR 的原生迭代轨迹和停止机制不同，不把原生 `iteration` 直接对齐。",
        "- uDSR 使用官方 DSO v3.0.0 的 TensorFlow 1.x CPU 路径；若环境不兼容，失败状态和日志保留在结果目录，不用其他重构版替代。",
        "- 测试集预测非法时保留失败，不回退选择另一条方程。",
        "",
        "![最终 ID/OOD 对照](comparison_metrics.png)",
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
    write_report(args.results_root / "REPORT.zh-CN.md", rows, args.results_root)


if __name__ == "__main__":
    main()
