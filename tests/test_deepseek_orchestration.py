from pathlib import Path

import run_deepseek_experiment


def test_command_supports_checkpoint_budget_extension(tmp_path: Path):
    command = run_deepseek_experiment.command(
        "oscillator1", tmp_path, stop_after_round=None, max_rounds=2500)

    assert command[command.index("--max-rounds") + 1] == "2500"
    assert command[command.index("--seed") + 1] == "1"
    assert "--resume" in command
    assert "--force-max-rounds" in command
    assert command[command.index("--log-path") + 1] == str(tmp_path / "oscillator1")
