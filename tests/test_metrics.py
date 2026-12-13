from lr4.metrics import metrics


def test_failed_episode_stays_in_denominator_and_pairs_are_preserved():
    manifest = {'tasks': {'a': {'reference_calls': 1, 'changes_state': False},
                          'b': {'reference_calls': 2, 'changes_state': True}}}
    def row(task, mode, success, reason):
        return {'task_id': task, 'mode': mode, 'success': success, 'stop_reason': reason,
                'failure_reason': None if success else reason, 'model_calls': 3, 'tool_calls': 2,
                'input_tokens': 100, 'output_tokens': 20, 'time_s': 1.0}
    result = metrics([row('a', 'react', True, 'answered'), row('b', 'react', False, 'model_error'),
                      row('a', 'plan', False, 'plan_invalid'), row('b', 'plan', True, 'answered')], manifest)
    assert result['modes']['react']['all']['n'] == 2
    assert result['modes']['react']['all']['success_rate'] == 0.5
    assert result['modes']['react']['all']['failures'] == {'model_error': 1}
    assert result['paired'] == {'n': 2, 'both_success': 0, 'react_only': 1,
                                'plan_only': 1, 'both_failed': 0, 'delta': 0.0}
    assert result['modes']['plan']['read_only']['n_success'] == 0
