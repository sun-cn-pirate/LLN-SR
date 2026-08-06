"""Summarize prompt-adapted DeepSeek runs against legacy and paper results."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from llmsr import results
from summarize_results import PAPER_RESULTS


def parse_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(',') if item.strip())


def diagnostics(records: list[dict]) -> dict:
    generated = [record for record in records if record.get('round', 0) > 0]
    count = max(1, len(generated))
    return {
        'initial_truncation_rate': sum(
            bool(record.get('attempts'))
            and record['attempts'][0].get('finish_reason') == 'length'
            for record in generated) / count,
        'final_truncation_rate': sum(
            record.get('finish_reason') == 'length' for record in generated) / count,
        'format_complete_rate': sum(
            record.get('format_status') == 'complete' for record in generated) / count,
        'repair_rate': sum(
            int(record.get('api_request_count', 1)) > 1 for record in generated) / count,
    }


def build_summaries(
        root: Path,
        data_root: Path,
        problems: tuple[str, ...],
        seeds: tuple[int, ...],
) -> list[dict]:
    output = []
    for problem in problems:
        for seed in seeds:
            directory = root / problem / f'seed_{seed}'
            records = results.load_records(directory)
            best = results.best_record(records)
            evaluation = results.fit_and_evaluate(best['function'], problem, data_root)
            accounting = results.usage_and_cost(records)
            trajectory = results.trajectory(records)
            results.write_trajectory(directory / 'trajectory.csv', trajectory)
            state_path = directory / 'final_state.json'
            if not state_path.exists():
                state_path = directory / 'checkpoints' / 'state.json'
            state = json.loads(state_path.read_text(encoding='utf-8'))
            summary = {
                'problem': problem,
                'seed': seed,
                'rounds': state['completed_rounds'],
                'candidates': state['sample_count'],
                'valid_candidates': state['valid_count'],
                'valid_ratio': state['valid_count'] / max(1, state['sample_count']),
                'elapsed_seconds': state['elapsed_seconds'],
                'best_sample_order': best['sample_order'],
                'best_function': best['function'],
                **diagnostics(records),
                **evaluation,
                'usage': accounting,
                'paper': PAPER_RESULTS[problem],
            }
            (directory / 'summary.json').write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
            output.append(summary)
    return output


def write_csv(path: Path, summaries: list[dict]) -> None:
    fields = [
        'problem', 'seed', 'rounds', 'candidates', 'valid_ratio',
        'initial_truncation_rate', 'final_truncation_rate',
        'format_complete_rate', 'repair_rate', 'train_nmse', 'id_nmse',
        'ood_nmse', 'elapsed_seconds', 'api_request_count', 'prompt_tokens',
        'completion_tokens', 'estimated_cost_usd',
    ]
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for item in summaries:
            writer.writerow({
                'problem': item['problem'], 'seed': item['seed'],
                'rounds': item['rounds'], 'candidates': item['candidates'],
                'valid_ratio': item['valid_ratio'],
                'initial_truncation_rate': item['initial_truncation_rate'],
                'final_truncation_rate': item['final_truncation_rate'],
                'format_complete_rate': item['format_complete_rate'],
                'repair_rate': item['repair_rate'],
                'train_nmse': item['metrics']['train']['nmse'],
                'id_nmse': item['metrics']['id']['nmse'],
                'ood_nmse': item['metrics']['ood']['nmse'],
                'elapsed_seconds': item['elapsed_seconds'],
                'api_request_count': item['usage']['api_request_count'],
                'prompt_tokens': item['usage']['prompt_tokens'],
                'completion_tokens': item['usage']['completion_tokens'],
                'estimated_cost_usd': item['usage']['estimated_cost_usd'],
            })


def legacy_summary(problem: str, legacy_root: Path) -> dict:
    return json.loads((legacy_root / problem / 'summary.json').read_text(encoding='utf-8'))


def plot_metrics(root: Path, summaries: list[dict], legacy_root: Path) -> None:
    problems = [item['problem'] for item in summaries]
    x = np.arange(len(problems))
    width = 0.20
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, split, title in zip(axes, ('id', 'ood'), ('ID NMSE', 'OOD NMSE')):
        legacy = [legacy_summary(problem, legacy_root)['metrics'][split]['nmse'] for problem in problems]
        adapted = [item['metrics'][split]['nmse'] for item in summaries]
        gpt = [PAPER_RESULTS[problem][f'gpt35_{split}'] for problem in problems]
        mixtral = [PAPER_RESULTS[problem][f'mixtral_{split}'] for problem in problems]
        axis.bar(x - 1.5 * width, legacy, width, label='DeepSeek v1 (512)')
        axis.bar(x - 0.5 * width, adapted, width, label='DeepSeek prompt-v2')
        axis.bar(x + 0.5 * width, gpt, width, label='Paper GPT-3.5')
        axis.bar(x + 1.5 * width, mixtral, width, label='Paper Mixtral')
        axis.set_yscale('log')
        axis.set_title(title)
        axis.set_xticks(x, problems, rotation=15)
        axis.grid(True, which='both', axis='y', alpha=0.25)
    axes[0].set_ylabel('NMSE = MSE / Var(y), log scale')
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(root / 'comparison_metrics.png', dpi=180)
    plt.close(figure)


def read_trajectory(path: Path) -> tuple[list[int], list[float]]:
    rows = list(csv.DictReader(path.open(encoding='utf-8')))
    pairs = [
        (int(row['round']), max(float(row['best_train_mse']), 1e-16))
        for row in rows if row.get('best_train_mse')
    ]
    return [item[0] for item in pairs], [item[1] for item in pairs]


def plot_convergence(root: Path, summaries: list[dict], legacy_root: Path) -> None:
    figure, axes = plt.subplots(1, len(summaries), figsize=(5 * len(summaries), 4.5))
    if len(summaries) == 1:
        axes = [axes]
    for axis, item in zip(axes, summaries):
        problem = item['problem']
        old_x, old_y = read_trajectory(legacy_root / problem / 'trajectory.csv')
        new_x, new_y = read_trajectory(root / problem / f"seed_{item['seed']}" / 'trajectory.csv')
        axis.plot(old_x, old_y, label='DeepSeek v1 (512)')
        axis.plot(new_x, new_y, label='DeepSeek prompt-v2')
        axis.set_yscale('log')
        axis.set_title(problem)
        axis.set_xlabel('Round')
        axis.grid(True, which='both', alpha=0.25)
    axes[0].set_ylabel('Best training MSE')
    axes[-1].legend()
    figure.tight_layout()
    figure.savefig(root / 'convergence_trajectories.png', dpi=180)
    plt.close(figure)


def write_report(path: Path, summaries: list[dict], legacy_root: Path) -> None:
    total_cost = sum(item['usage']['estimated_cost_usd'] for item in summaries)
    lines = [
        '# LLM-SR × DeepSeek 简洁提示词复现报告', '',
        '本实验固定随机种子 1，仅用于初步趋势验证，不宣称统计显著或严格复现论文数值。',
        '搜索只使用训练集；最佳方程参数冻结后计算 ID/OOD。NMSE 定义为 `MSE / Var(y)`。', '',
        '## 汇总', '',
        '| Benchmark | 合法率 | 初始截断率 | 最终截断率 | 修复率 | ID NMSE | OOD NMSE | 旧版 OOD | API请求 | 费用(USD) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for item in summaries:
        old = legacy_summary(item['problem'], legacy_root)
        lines.append(
            f"| {item['problem']} | {item['valid_ratio']:.2%} | "
            f"{item['initial_truncation_rate']:.2%} | {item['final_truncation_rate']:.2%} | "
            f"{item['repair_rate']:.2%} | {item['metrics']['id']['nmse']:.6g} | "
            f"{item['metrics']['ood']['nmse']:.6g} | {old['metrics']['ood']['nmse']:.6g} | "
            f"{item['usage']['api_request_count']} | {item['usage']['estimated_cost_usd']:.4f} |"
        )
    lines.extend(['', f'总估算费用：`${total_cost:.4f}` USD。', '', '## 最佳方程', ''])
    for item in summaries:
        lines.extend([
            f"### {item['problem']}", '', '```python', item['best_function'], '```', '',
            f"优化参数：`{item['optimized_params']}`", '',
        ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--results-root', type=Path, required=True)
    parser.add_argument('--legacy-root', type=Path, default=Path('results/deepseek-v4-flash'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--problems', default='oscillator1,oscillator2,bactgrow,stressstrain')
    parser.add_argument('--seeds', default='1')
    args = parser.parse_args()
    problems = parse_csv(args.problems)
    seeds = tuple(int(value) for value in parse_csv(args.seeds))
    summaries = build_summaries(args.results_root, args.data_root, problems, seeds)
    write_csv(args.results_root / 'summary.csv', summaries)
    plot_metrics(args.results_root, summaries, args.legacy_root)
    plot_convergence(args.results_root, summaries, args.legacy_root)
    write_report(args.results_root / 'REPORT.zh-CN.md', summaries, args.legacy_root)


if __name__ == '__main__':
    main()
