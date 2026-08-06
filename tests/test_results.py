from __future__ import annotations

import numpy as np
import pandas as pd

from llmsr import results


def test_fit_on_train_and_freeze_for_test(tmp_path):
    problem = tmp_path / 'linear'
    problem.mkdir()
    for name, x in (
        ('train.csv', np.linspace(-1, 1, 30)),
        ('test_id.csv', np.linspace(-0.8, 0.8, 15)),
        ('test_ood.csv', np.linspace(2, 3, 15)),
    ):
        frame = pd.DataFrame({'x': x, 'y': 2.5 * x - 0.75})
        frame.to_csv(problem / name, index=False)

    evaluation = results.fit_and_evaluate(
        'def equation(x, params):\n    return params[0] * x + params[1]\n',
        'linear',
        tmp_path,
    )
    assert evaluation['metrics']['train']['nmse'] < 1e-12
    assert evaluation['metrics']['id']['nmse'] < 1e-12
    assert evaluation['metrics']['ood']['nmse'] < 1e-12


def test_usage_cost_accounts_for_cache_fields():
    records = [{
        'usage': {
            'prompt_tokens': 150,
            'prompt_cache_hit_tokens': 100,
            'prompt_cache_miss_tokens': 50,
            'completion_tokens': 25,
            'total_tokens': 175,
        }
    }]
    accounting = results.usage_and_cost(records)
    expected = 100 * 0.0028 / 1e6 + 50 * 0.14 / 1e6 + 25 * 0.28 / 1e6
    assert accounting['estimated_cost_usd'] == expected
    assert accounting['api_request_count'] == 1
