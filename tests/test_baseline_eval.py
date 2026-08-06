import numpy as np
import pandas as pd
import pytest

from llmsr.baseline_eval import (
    compile_symbolic_expression,
    evaluate_frozen_predictor,
    load_split,
    minimum_training_loss_position,
    prediction_metrics,
)


def make_problem(tmp_path):
    root = tmp_path / "oscillator1"
    root.mkdir()
    pd.DataFrame({"x": [0.0, 1.0], "v": [1.0, 2.0], "a": [2.0, 4.0]}).to_csv(root / "train.csv", index=False)
    pd.DataFrame({"x": [2.0], "v": [3.0], "a": [6.0]}).to_csv(root / "test_id.csv", index=False)
    pd.DataFrame({"x": [3.0], "v": [4.0], "a": [8.0]}).to_csv(root / "test_ood.csv", index=False)
    return root


def test_csv_mapping_and_nmse(tmp_path):
    root = make_problem(tmp_path)
    x, y, columns = load_split(root / "train.csv")
    assert columns == ["x", "v", "a"]
    assert x.shape == (2, 2)
    assert y.tolist() == [2.0, 4.0]
    metrics = prediction_metrics([1.0, 5.0], y)
    assert metrics["mse"] == pytest.approx(1.0)
    assert metrics["nmse"] == pytest.approx(1.0)


def test_pysr_and_udsr_expression_parsing():
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    parsed, pysr_predict = compile_symbolic_expression("sin(x) + v", ["x", "v"])
    assert "sin" in str(parsed)
    assert np.allclose(pysr_predict(x), np.sin(x[:, 0]) + x[:, 1])
    _, udsr_predict = compile_symbolic_expression("add(X_0, mul(X_1, X_1))", ["x", "v"])
    assert np.allclose(udsr_predict(x), x[:, 0] + x[:, 1] ** 2)


def test_selection_uses_only_finite_training_losses():
    assert minimum_training_loss_position([np.nan, 3.0, 1.0, 2.0]) == 2
    with pytest.raises(ValueError, match="No finite"):
        minimum_training_loss_position([np.nan, np.inf])


def test_frozen_predictor_evaluates_all_splits_after_selection(tmp_path):
    make_problem(tmp_path)
    calls = []

    def selected_predictor(x):
        calls.append(x.copy())
        return 2.0 * x[:, 1]

    train_x = np.array([[0.0, 1.0], [1.0, 2.0]])
    train_y = np.array([2.0, 4.0])
    metrics = evaluate_frozen_predictor(
        selected_predictor,
        "oscillator1",
        tmp_path,
        train_data=(train_x, train_y),
    )
    assert len(calls) == 3
    assert all(metrics[split]["mse"] == 0.0 for split in ("train", "id", "ood"))


def test_illegal_prediction_is_recorded_without_fallback(tmp_path):
    make_problem(tmp_path)

    def bad_outside_train(x):
        if np.max(x[:, 0]) > 1:
            return np.full(len(x), np.nan)
        return 2.0 * x[:, 1]

    metrics = evaluate_frozen_predictor(bad_outside_train, "oscillator1", tmp_path)
    assert metrics["train"]["valid"] is True
    assert metrics["id"]["valid"] is False
    assert "NaN or infinity" in metrics["id"]["error"]
    assert metrics["ood"]["valid"] is False
