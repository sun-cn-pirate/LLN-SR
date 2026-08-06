"""Build tracked summaries, plots, and a Chinese reproduction report."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from llmsr import results


PROBLEMS = ('oscillator1', 'oscillator2', 'bactgrow', 'stressstrain')
PAPER_RESULTS = {
    'oscillator1': {'mixtral_id': 7.89e-8, 'mixtral_ood': 2e-4, 'gpt35_id': 4.65e-7, 'gpt35_ood': 5e-4},
    'oscillator2': {'mixtral_id': 3e-3, 'mixtral_ood': 2.91e-2, 'gpt35_id': 2.12e-7, 'gpt35_ood': 3.81e-5},
    'bactgrow': {'mixtral_id': 2.6e-3, 'mixtral_ood': 3.7e-3, 'gpt35_id': 2.14e-2, 'gpt35_ood': 2.64e-2},
    'stressstrain': {'mixtral_id': 1.62e-2, 'mixtral_ood': 9.46e-2, 'gpt35_id': 2.10e-2, 'gpt35_ood': 5.16e-2},
}


def build_summary(results_root: Path, data_root: Path) -> list[dict]:
    summaries = []
    for problem in PROBLEMS:
        directory = results_root / problem
        records = results.load_records(directory)
        best = results.best_record(records)
        evaluation = results.fit_and_evaluate(best['function'], problem, data_root)
        accounting = results.usage_and_cost(records)
        trajectory = results.trajectory(records)
        results.write_trajectory(directory / 'trajectory.csv', trajectory)
        mse_at_1000 = next(
            (row['best_train_mse'] for row in trajectory if row['round'] == 1000), None)
        final_mse = trajectory[-1]['best_train_mse']
        improvement_after_1000 = None
        if mse_at_1000 is not None and final_mse is not None:
            improvement_after_1000 = (
                mse_at_1000 - final_mse) / max(abs(mse_at_1000), 1e-12)
        state_path = directory / 'final_state.json'
        if not state_path.exists():
            state_path = directory / 'checkpoints' / 'state.json'
        state = json.loads(state_path.read_text(encoding='utf-8'))
        summary = {
            'problem': problem,
            'rounds': state['completed_rounds'],
            'candidates': state['sample_count'],
            'valid_candidates': state['valid_count'],
            'valid_ratio': state['valid_count'] / max(state['sample_count'], 1),
            'extended': state['extended'],
            'extension_reason': state['extension_reason'],
            'elapsed_seconds': state['elapsed_seconds'],
            'best_sample_order': best['sample_order'],
            'best_function': best['function'],
            'best_train_mse_at_round_1000': mse_at_1000,
            'best_train_mse_final': final_mse,
            'relative_train_improvement_after_round_1000': improvement_after_1000,
            **evaluation,
            'usage': accounting,
            'paper': PAPER_RESULTS[problem],
        }
        (directory / 'summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        summaries.append(summary)
    return summaries


def write_combined_csv(path: Path, summaries: list[dict]) -> None:
    fields = [
        'problem', 'rounds', 'candidates', 'valid_ratio', 'extended',
        'train_nmse', 'id_nmse', 'ood_nmse', 'elapsed_seconds',
        'prompt_tokens', 'completion_tokens', 'estimated_cost_usd',
    ]
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for item in summaries:
            writer.writerow({
                'problem': item['problem'],
                'rounds': item['rounds'],
                'candidates': item['candidates'],
                'valid_ratio': item['valid_ratio'],
                'extended': item['extended'],
                'train_nmse': item['metrics']['train']['nmse'],
                'id_nmse': item['metrics']['id']['nmse'],
                'ood_nmse': item['metrics']['ood']['nmse'],
                'elapsed_seconds': item['elapsed_seconds'],
                'prompt_tokens': item['usage']['prompt_tokens'],
                'completion_tokens': item['usage']['completion_tokens'],
                'estimated_cost_usd': item['usage']['estimated_cost_usd'],
            })


def plot_trajectories(results_root: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for problem in PROBLEMS:
        path = results_root / problem / 'trajectory.csv'
        rows = list(csv.DictReader(path.open(encoding='utf-8')))
        x = [int(row['round']) for row in rows]
        y = [max(float(row['best_train_mse']), 1e-16) for row in rows if row['best_train_mse']]
        axis.plot(x[:len(y)], y, label=problem)
    axis.set_yscale('log')
    axis.set_xlabel('Round')
    axis.set_ylabel('Best training MSE')
    axis.set_title('LLM-SR × DeepSeek search trajectories')
    axis.grid(True, which='both', alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(results_root / 'search_trajectories.png', dpi=180)
    plt.close(figure)


def write_report(path: Path, summaries: list[dict]) -> None:
    total_cost = sum(item['usage']['estimated_cost_usd'] for item in summaries)
    lines = [
        '# LLM-SR × DeepSeek 初步趋势复现报告', '',
        '本实验为单次随机运行，不代表统计显著结果，也不构成论文严格数值复现。',
        '四项均从原有 1000 轮检查点继续搜索到 2500 轮；短暂 API 故障均通过检查点恢复。',
        'NMSE 定义为 `MSE / Var(y)`；最佳方程仅在训练集拟合参数，ID/OOD 使用冻结参数。', '',
        '## 汇总', '',
        '| Benchmark | 轮数 | 合法率 | 1000→2500 Train MSE 改善 | Train NMSE | ID NMSE | OOD NMSE | 估算费用(USD) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for item in summaries:
        lines.append(
            f"| {item['problem']} | {item['rounds']} | {item['valid_ratio']:.2%} | "
            f"{item['relative_train_improvement_after_round_1000']:.2%} | "
            f"{item['metrics']['train']['nmse']:.6g} | {item['metrics']['id']['nmse']:.6g} | "
            f"{item['metrics']['ood']['nmse']:.6g} | {item['usage']['estimated_cost_usd']:.4f} |"
        )
    lines.extend(['', f'总估算费用：`${total_cost:.4f}` USD。', '', '## 最佳方程', ''])
    for item in summaries:
        function = '\n'.join(
            line.rstrip() for line in item['best_function'].splitlines())
        lines.extend([
            f"### {item['problem']}", '',
            f"自适应判断：`{item['extension_reason']}`", '',
            '```python', function, '```', '',
            f"优化参数：`{item['optimized_params']}`", '',
            f"论文非严格对照：Mixtral ID/OOD = "
            f"{item['paper']['mixtral_id']}/{item['paper']['mixtral_ood']}；"
            f"GPT-3.5 ID/OOD = {item['paper']['gpt35_id']}/{item['paper']['gpt35_ood']}。", '',
        ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--results-root', type=Path, default=Path('results/deepseek-v4-flash'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    args = parser.parse_args()
    summaries = build_summary(args.results_root, args.data_root)
    write_combined_csv(args.results_root / 'summary.csv', summaries)
    plot_trajectories(args.results_root)
    write_report(args.results_root / 'REPORT.zh-CN.md', summaries)


if __name__ == '__main__':
    main()
