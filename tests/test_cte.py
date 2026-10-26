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
    assert perfect_res['RCTE@4'] == 0
    assert perfect_res['DCTE@4'] == 0
    assert perfect_res['ECTE@4'] == 0
    assert missed_res['CTE@4(2)'] == pytest.approx(0.5)
    assert missed_res['CTE@4(4)'] == pytest.approx(1.0)
    assert missed_res['RCTE@4'] == pytest.approx(1.0)
    assert missed_res['DCTE@4'] == pytest.approx(0.0)
    assert missed_res['ECTE@4'] == pytest.approx(1.0)


def test_cte_summary_results_align_fields_and_values():
    metric = _metric()
    missed = metric.eval_sequence(_sequence(
        [[0], [0], [0], [0]],
        [[], [], [], []],
        [np.empty((1, 0)) for _ in range(4)],
    ))

    missed['DCTE@4'] = -0.25
    summary = metric.summary_results({'COMBINED_SEQ': missed})

    assert list(summary) == metric.summary_fields
    assert summary == {
        'CTE@4(1)': '25',
        'CTE@4(2)': '50',
        'CTE@4(4)': '100',
        'RCTE@4': '100',
        'DCTE@4': '-0.25',
        'ECTE@4': '100',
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
    assert result['RCTE@4'] == pytest.approx(0.5)
    assert result['DCTE@4'] == pytest.approx(0.0)
    assert result['ECTE@4'] == pytest.approx(1.0)
    for field in (metric.rate_field, metric.drift_field, metric.endpoint_field):
        assert result[field] == pytest.approx((dense[field] + 4 * sparse[field]) / 2)


def test_cte_macro_correction_preserves_rates_above_one():
    metric = trackeval.metrics.CTE(dict(MAX_TIME=4, TIME_INTERVAL=1, PRINT_CONFIG=False))
    sparse = metric.eval_sequence(_sequence(
        [[], [], [], [0]], [[], [], [], []],
        [np.empty((0, 0)) for _ in range(3)] + [np.empty((1, 0))],
    ))
    result = metric.combine_classes_class_averaged({'sparse': sparse})

    assert result['ECTE@4'] == 1.0
    assert result['RCTE@4'] == pytest.approx(24 / 19)
    assert result['DCTE@4'] == pytest.approx(160 / 19)
    for field in (metric.rate_field, metric.drift_field, metric.endpoint_field):
        assert result[field] == pytest.approx(4 * sparse[field])


@pytest.mark.parametrize('curvature', [-0.2, 0.0, 0.2])
def test_cte_recovers_quadratic_rate_and_drift(curvature):
    metric = trackeval.metrics.CTE(dict(MAX_TIME=100, TIME_INTERVAL=10, PRINT_CONFIG=False))
    x = metric.sample_times / 100
    # Analytic curve: C'(x) = 0.5 + 2*curvature*x, C''(x) = 2*curvature.
    result = metric._set_curve_fields({}, 0.5 * x + curvature * x ** 2)

    assert result['RCTE@100'] == pytest.approx(0.5 + curvature * (1 + 0.05))
    assert result['DCTE@100'] == pytest.approx(2 * curvature)
    assert result['ECTE@100'] == pytest.approx(0.5 + curvature)


def test_cte_fixes_measured_endpoint_and_does_not_use_observed_secant():
    metric = trackeval.metrics.CTE(dict(MAX_TIME=4, TIME_INTERVAL=1, PRINT_CONFIG=False))
    # Non-quadratic observations distinguish the constrained fit from a free intercept or secant.
    result = metric._set_curve_fields({}, [0.0, 0.25, 0.25, 0.5])

    assert result['RCTE@4'] == pytest.approx(12 / 19)
    assert result['DCTE@4'] == pytest.approx(4 / 19)
    assert result['ECTE@4'] == 0.5


def test_cte_warmup_cost_changes_endpoint_without_changing_later_trend():
    metric = trackeval.metrics.CTE(dict(MAX_TIME=40, TIME_INTERVAL=1, PRINT_CONFIG=False))
    missed = metric.eval_sequence(_sequence(
        [[0]] * 40, [[]] * 40, [np.empty((1, 0)) for _ in range(40)],
    ))
    initialized = metric.eval_sequence(_sequence(
        [[0]] * 40, [[0]] * 2 + [[]] * 38,
        [[[1]]] * 2 + [np.empty((1, 0)) for _ in range(38)],
    ))

    assert missed['ECTE@40'] == 1.0
    assert initialized['ECTE@40'] == pytest.approx(0.95)
    assert missed['CTE@40(1)'] == pytest.approx(0.025)
    assert initialized['CTE@40(1)'] == 0.0
    for result in (missed, initialized):
        assert result['RCTE@40'] == pytest.approx(1.0)
        assert result['DCTE@40'] == pytest.approx(0.0)


def test_cte_warmup_does_not_reset_causal_history():
    data = _sequence([[0]] * 4, [[0], [0], [1], [1]], [[[1]]] * 4)
    config = dict(MAX_TIME=4, TIME_INTERVAL=1, PRINT_CONFIG=False)
    full = trackeval.metrics.CTE(dict(config, WARMUP_FRACTION=0.0))
    warmed = trackeval.metrics.CTE(dict(config, WARMUP_FRACTION=0.5))
    full_result, warmed_result = full.eval_sequence(data), warmed.eval_sequence(data)

    for field in full.point_fields + [full.endpoint_field]:
        assert warmed_result[field] == full_result[field]
    expected = ((1 - np.sqrt(1 / 3)) + (1 - np.sqrt(1 / 2))) / 4
    assert warmed_result['ECTE@4'] == pytest.approx(expected)


def test_cte_includes_exact_warmup_boundary_and_endpoint():
    metric = trackeval.metrics.CTE(dict(MAX_TIME=101, TIME_INTERVAL=30, PRINT_CONFIG=False))
    # ceil(5% * 101) = 6, independent of the plotting interval.
    assert metric.sample_times.tolist() == [6, 30, 60, 90, 101]
    result = metric.eval_sequence(_sequence(
        [[0]] * 101, [[]] * 101, [np.empty((1, 0)) for _ in range(101)],
    ))

    assert result['CTE@101(6)'] == pytest.approx(6 / 101)
    assert result['RCTE@101'] == pytest.approx(1.0)
    assert result['DCTE@101'] == pytest.approx(0.0)
    assert result['ECTE@101'] == 1.0


@pytest.mark.parametrize('fraction, expected_start', [
    (0.0, 0),
    (0.05, 5),
    (0.0699999, 7),
    (0.07, 7),
    (0.07000000000000002, 8),
    (0.0700001, 8),
])
def test_cte_warmup_boundary_uses_decimal_fraction(fraction, expected_start):
    metric = trackeval.metrics.CTE(dict(
        MAX_TIME=100, TIME_INTERVAL=10, WARMUP_FRACTION=fraction, PRINT_CONFIG=False,
    ))

    assert metric.fit_start == expected_start


def test_cte_trend_includes_error_after_decimal_warmup_boundary():
    metric = trackeval.metrics.CTE(dict(
        MAX_TIME=100, TIME_INTERVAL=50, WARMUP_FRACTION=0.07, PRINT_CONFIG=False,
    ))
    result = metric.eval_sequence(_sequence(
        [[0]] * 100,
        [[0]] * 7 + [[]] + [[0]] * 92,
        [[[1]]] * 7 + [np.empty((1, 0))] + [[[1]]] * 92,
    ))

    # The quadratic interpolates C(7) = 0 and C(50) = C(100) = 0.01.
    assert result['RCTE@100'] == pytest.approx(1 / 93)
    assert result['DCTE@100'] == pytest.approx(-200 / 3999)
    assert result['ECTE@100'] == pytest.approx(0.01)
    assert result['CTE@100(7)'] == 0.0


def test_cte_zero_warmup_uses_origin_without_adding_a_reported_frame():
    metric = trackeval.metrics.CTE(dict(
        MAX_TIME=2, TIME_INTERVAL=1, WARMUP_FRACTION=0.0, PRINT_CONFIG=False,
    ))
    result = metric.eval_sequence(_sequence(
        [[0], [0]], [[], []], [np.empty((1, 0)) for _ in range(2)],
    ))

    assert metric.sample_times.tolist() == [1, 2]
    assert result['RCTE@2'] == pytest.approx(1.0)
    assert result['DCTE@2'] == pytest.approx(0.0)
    assert result['ECTE@2'] == 1.0


@pytest.mark.parametrize('config', [
    dict(MAX_TIME=4, TIME_INTERVAL=4),
    dict(MAX_TIME=2, TIME_INTERVAL=1),
    dict(MAX_TIME=4, TIME_INTERVAL=1, WARMUP_FRACTION=0.75),
])
def test_cte_requires_two_fit_points_before_endpoint(config):
    with pytest.raises(trackeval.utils.TrackEvalException, match='at least three distinct fit points'):
        trackeval.metrics.CTE(dict(config, PRINT_CONFIG=False))


@pytest.mark.parametrize('fraction', [-0.1, 1.0, np.nan, np.inf])
def test_cte_rejects_invalid_warmup_fraction(fraction):
    with pytest.raises(trackeval.utils.TrackEvalException, match='WARMUP_FRACTION must be'):
        trackeval.metrics.CTE(dict(
            MAX_TIME=100, TIME_INTERVAL=10, WARMUP_FRACTION=fraction, PRINT_CONFIG=False,
        ))
