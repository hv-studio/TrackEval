import numpy as np
import pytest

import trackeval


def _sequence(gt_ids, tracker_ids, similarity):
    unique_gt = {int(identity) for frame in gt_ids for identity in frame}
    unique_tracker = {int(identity) for frame in tracker_ids for identity in frame}
    return {
        'num_timesteps': len(gt_ids),
        'num_gt_ids': len(unique_gt),
        'num_tracker_ids': len(unique_tracker),
        'num_gt_dets': sum(len(frame) for frame in gt_ids),
        'num_tracker_dets': sum(len(frame) for frame in tracker_ids),
        'gt_ids': [np.asarray(frame, dtype=int) for frame in gt_ids],
        'tracker_ids': [np.asarray(frame, dtype=int) for frame in tracker_ids],
        'similarity_scores': [np.asarray(frame, dtype=float) for frame in similarity],
    }


def _metric():
    return trackeval.metrics.CTE(dict(MAX_TIME=4, TIME_INTERVAL=2, PRINT_CONFIG=False))


def test_cte_perfect_and_missed_sequences():
    metric = _metric()
    perfect = _sequence(
        [[0], [0], [0], [0]],
        [[0], [0], [0], [0]],
        [[[1]], [[1]], [[1]], [[1]]],
    )
    missed = _sequence(
        [[0], [0], [0], [0]],
        [[], [], [], []],
        [np.empty((1, 0)) for _ in range(4)],
    )

    perfect_res = metric.eval_sequence(perfect)
    missed_res = metric.eval_sequence(missed)

    assert perfect_res['CTE@4(2)'] == 0
    assert perfect_res['CTE@4(4)'] == 0
    assert perfect_res['ACTE@4'] == 0
    assert perfect_res['gamma_1'] == 0
    assert missed_res['CTE@4(2)'] == pytest.approx(0.5)
    assert missed_res['CTE@4(4)'] == pytest.approx(1.0)
    assert missed_res['ACTE@4'] == pytest.approx(0.5)
    assert missed_res['gamma_1'] == pytest.approx(0.0)


def test_cte_summary_results_align_fields_and_values():
    metric = _metric()
    missed = metric.eval_sequence(_sequence(
        [[0], [0], [0], [0]],
        [[], [], [], []],
        [np.empty((1, 0)) for _ in range(4)],
    ))

    summary = metric.summary_results({'COMBINED_SEQ': missed})

    assert list(summary) == metric.summary_fields
    assert summary == {
        'CTE@4(2)': '50',
        'CTE@4(4)': '100',
        'ACTE@4': '50',
        'gamma_1': '0',
    }


def test_cte_uses_causal_association_history():
    metric = _metric()
    switched = _sequence(
        [[0], [0], [0], [0]],
        [[0], [0], [1], [1]],
        [[[1]], [[1]], [[1]], [[1]]],
    )

    result = metric.eval_sequence(switched)
    expected = ((1 - np.sqrt(1 / 3)) + (1 - np.sqrt(1 / 2))) / 4

    assert result['CTE@4(2)'] == 0
    assert result['CTE@4(4)'] == pytest.approx(expected)


def test_cte_combines_sequences_at_each_timestep():
    metric = _metric()
    perfect = metric.eval_sequence(_sequence(
        [[0], [0], [0], [0]],
        [[0], [0], [0], [0]],
        [[[1]], [[1]], [[1]], [[1]]],
    ))
    short_missed = metric.eval_sequence(_sequence(
        [[0], [0]],
        [[], []],
        [np.empty((1, 0)) for _ in range(2)],
    ))

    result = metric.combine_sequences({'perfect': perfect, 'short_missed': short_missed})
    expected = (0.5 + 1 - np.sqrt(0.5)) / 4

    assert result['CTE@4(2)'] == pytest.approx(expected)
    assert result['CTE@4(4)'] == pytest.approx(expected)


def test_cte_macro_average_corrects_valid_frames_and_ignores_unsupported_classes():
    metric = _metric()
    dense = metric.eval_sequence(_sequence(
        [[0], [0], [0], [0]],
        [[], [], [], []],
        [np.empty((1, 0)) for _ in range(4)],
    ))
    sparse = metric.eval_sequence(_sequence(
        [[0], [], [], []],
        [[], [], [], []],
        [np.empty((1, 0)), np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0))],
    ))
    unsupported = metric.eval_sequence(_sequence(
        [[], [], [], []],
        [[0], [0], [0], [0]],
        [np.empty((0, 1)) for _ in range(4)],
    ))

    result = metric.combine_classes_class_averaged({
        'dense': dense,
        'sparse': sparse,
        'unsupported': unsupported,
    })

    assert result['CTE@4(2)'] == pytest.approx(0.75)
    assert result['CTE@4(4)'] == pytest.approx(1.0)
    assert result['ACTE@4'] == pytest.approx(0.625)
    assert result['gamma_1'] == pytest.approx(-2.0)


def test_cte_requires_two_sampled_intervals():
    with pytest.raises(trackeval.utils.TrackEvalException, match='at least two sampled'):
        trackeval.metrics.CTE(dict(MAX_TIME=4, TIME_INTERVAL=4, PRINT_CONFIG=False))
