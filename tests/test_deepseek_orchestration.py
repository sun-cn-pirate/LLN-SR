from pathlib import Path
import gzip
import json

import run_deepseek_experiment


def test_command_supports_checkpoint_budget_extension(tmp_path: Path):
    command = run_deepseek_experiment.command(
        "oscillator1", tmp_path, stop_after_round=None, max_rounds=2500)

    assert command[command.index("--max-rounds") + 1] == "2500"
    assert command[command.index("--seed") + 1] == "1"
    assert "--resume" in command
    assert "--force-max-rounds" in command
    assert command[command.index("--log-path") + 1] == str(
        tmp_path / "oscillator1" / "seed_1")
    assert command[command.index("--prompt-profile") + 1] == "deepseek-compact-v2"
    assert command[command.index("--api-max-tokens") + 1] == "1024"
    assert command[command.index("--format-retries") + 1] == "1"
    assert command[command.index("--num-evaluators") + 1] == "4"


def test_smoke_metrics_read_compact_shards(tmp_path: Path):
    sample_dir = tmp_path / 'samples'
    sample_dir.mkdir()
    records = [
        {
            'sample_order': index,
            'round': 1,
            'valid': index != 2,
            'finish_reason': 'stop',
            'format_status': 'complete',
            'api_request_count': 2 if index == 1 else 1,
            'attempts': [{'finish_reason': 'length' if index == 1 else 'stop'}],
        }
        for index in range(1, 5)
    ]
    with gzip.open(sample_dir / 'shard_000000_000099.json.gz', 'wt', encoding='utf-8') as handle:
        json.dump(records, handle)
    metrics = run_deepseek_experiment.smoke_metrics(tmp_path)
    assert metrics['candidates'] == 4
    assert metrics['valid_rate'] == 0.75
    assert metrics['initial_truncation_rate'] == 0.25
    assert metrics['final_truncation_rate'] == 0.0
    assert metrics['repair_rate'] == 0.25
