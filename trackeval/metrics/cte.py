from decimal import ROUND_CEILING, Decimal

import numpy as np
from scipy.optimize import linear_sum_assignment

from ._base_metric import _BaseMetric
from .. import _timing, utils
from ..utils import TrackEvalException


class CTE(_BaseMetric):
    """Causal tracking error with endpoint-anchored rate and rate-drift scalars."""

    @staticmethod
    def get_default_config():
        """Return the default CTE configuration."""
        return {
            'MAX_TIME': None,
            'TIME_INTERVAL': None,
            'WARMUP_FRACTION': 0.05,
            'THRESHOLD': 0.5,
            'PRINT_CONFIG': True,
        }

    def __init__(self, config=None):
        super().__init__()
        self.config = utils.init_config(config, self.get_default_config(), self.get_name())
        if self.config['MAX_TIME'] is None or self.config['TIME_INTERVAL'] is None:
            raise TrackEvalException('CTE requires MAX_TIME and TIME_INTERVAL.')

        self.max_time = int(self.config['MAX_TIME'])
        self.time_interval = int(self.config['TIME_INTERVAL'])
        self.warmup_fraction = float(self.config['WARMUP_FRACTION'])
        self.threshold = float(self.config['THRESHOLD'])
        if self.max_time <= 0 or self.time_interval <= 0:
            raise TrackEvalException('CTE MAX_TIME and TIME_INTERVAL must be positive.')
        if not 0 <= self.threshold <= 1:
            raise TrackEvalException('CTE THRESHOLD must be between 0 and 1.')
        if not 0 <= self.warmup_fraction < 1:
            raise TrackEvalException('CTE WARMUP_FRACTION must be in [0, 1).')

        # Interpret the configured fraction in decimal when selecting the boundary frame.
        boundary = Decimal(str(self.warmup_fraction)) * self.max_time
        self.fit_start = int(boundary.to_integral_value(rounding=ROUND_CEILING))
        self.sample_times = np.arange(self.time_interval, self.max_time + 1, self.time_interval, dtype=int)
        boundaries = [self.max_time] + ([self.fit_start] if self.fit_start > 0 else [])
        self.sample_times = np.unique(np.concatenate((self.sample_times, boundaries)))
        # Include the exact warmup boundary; never interpolate a cumulative error.
        times = np.concatenate(([0], self.sample_times))
        self._fit_mask = times >= self.fit_start
        if self._fit_mask.sum() < 3:
            raise TrackEvalException(
                'CTE requires at least three distinct fit points from the warmup boundary through MAX_TIME '
                '(two before the endpoint). Reduce TIME_INTERVAL or WARMUP_FRACTION.'
            )
        x = times[self._fit_mask] / self.max_time
        h = x - 1
        # C_hat(x) = ECTE + RCTE*h + DCTE/2*(x-x_start)*h.
        self._trend_design = np.column_stack((h, 0.5 * (x - x[0]) * h))

        self.point_fields = [f'CTE@{self.max_time}({time})' for time in self.sample_times]
        self.rate_field = f'RCTE@{self.max_time}'
        self.drift_field = f'DCTE@{self.max_time}'
        self.endpoint_field = f'ECTE@{self.max_time}'
        self.integer_fields = ['CTE_Valid_Frames', 'CTE_GT_Dets']
        self.float_fields = self.point_fields + [self.rate_field, self.drift_field, self.endpoint_field]
        self.fields = self.float_fields + self.integer_fields
        self.summary_fields = self.float_fields

        self._stat_fields = ('_CTE_TP', '_CTE_FP', '_CTE_FN', '_CTE_AssSum', '_CTE_AssCount', '_CTE_GT_Dets')

    @_timing.time
    def eval_sequence(self, data):
        """Calculate causal sufficient statistics for one sequence and class."""
        res = {field: np.zeros(self.max_time, dtype=np.float64) for field in self._stat_fields}
        gt_count = np.zeros(data['num_gt_ids'], dtype=np.int64)
        tracker_count = np.zeros(data['num_tracker_ids'], dtype=np.int64)
        matches_count = np.zeros((data['num_gt_ids'], data['num_tracker_ids']), dtype=np.int64)

        for t, (gt_ids_t, tracker_ids_t) in enumerate(zip(data['gt_ids'], data['tracker_ids'])):
            if t >= self.max_time:
                break
            res['_CTE_GT_Dets'][t] = len(gt_ids_t)
            if len(gt_ids_t) == 0 or len(tracker_ids_t) == 0:
                res['_CTE_FN'][t] = len(gt_ids_t)
                res['_CTE_FP'][t] = len(tracker_ids_t)
                continue

            similarity = data['similarity_scores'][t]
            eligible = similarity >= self.threshold - np.finfo(float).eps
            cardinality_weight = min(len(gt_ids_t), len(tracker_ids_t)) + 1
            score_mat = eligible * (cardinality_weight + similarity)
            match_rows, match_cols = linear_sum_assignment(-score_mat)
            matched = eligible[match_rows, match_cols]
            match_rows, match_cols = match_rows[matched], match_cols[matched]
            matched_gt_ids = gt_ids_t[match_rows]
            matched_tracker_ids = tracker_ids_t[match_cols]

            num_matches = len(match_rows)
            res['_CTE_TP'][t] = num_matches
            res['_CTE_FN'][t] = len(gt_ids_t) - num_matches
            res['_CTE_FP'][t] = len(tracker_ids_t) - num_matches
            if num_matches == 0:
                continue

            assessable = gt_count[matched_gt_ids] + tracker_count[matched_tracker_ids] > 0
            gt_count[matched_gt_ids] += 1
            tracker_count[matched_tracker_ids] += 1
            matches_count[matched_gt_ids, matched_tracker_ids] += 1
            if assessable.any():
                gt_ids = matched_gt_ids[assessable]
                tracker_ids = matched_tracker_ids[assessable]
                matched_count = matches_count[gt_ids, tracker_ids]
                association = matched_count / (
                    gt_count[gt_ids] + tracker_count[tracker_ids] - matched_count
                )
                res['_CTE_AssSum'][t] = association.sum()
                res['_CTE_AssCount'][t] = len(association)

        return self._compute_final_fields(res)

    def combine_sequences(self, all_res):
        """Combine aligned per-frame sufficient statistics across sequences."""
        res = {
            field: sum((seq_res[field] for seq_res in all_res.values()), np.zeros(self.max_time))
            for field in self._stat_fields
        }
        return self._compute_final_fields(res)

    def combine_classes_class_averaged(self, all_res, ignore_empty_classes=False):
        """Combine GT-supported classes using the CTE valid-frame correction."""
        supported = [res for res in all_res.values() if res['CTE_GT_Dets'] > 0]
        if not supported:
            raise TrackEvalException('CTE class aggregation requires at least one GT-supported class.')

        sample_values = np.mean([
            np.asarray([res[field] for field in self.point_fields])
            * self.max_time / res['CTE_Valid_Frames']
            for res in supported
        ], axis=0)
        res = {
            'CTE_Valid_Frames': sum(class_res['CTE_Valid_Frames'] for class_res in supported),
            'CTE_GT_Dets': sum(class_res['CTE_GT_Dets'] for class_res in supported),
        }
        return self._set_curve_fields(res, sample_values)

    def combine_classes_det_averaged(self, all_res):
        """Use the defined corrected class average for combined-class CTE."""
        return self.combine_classes_class_averaged(all_res)

    def _compute_final_fields(self, res):
        opportunities = res['_CTE_TP'] + res['_CTE_FP'] + res['_CTE_FN']
        det_valid = opportunities > 0
        ass_valid = res['_CTE_AssCount'] > 0
        det_a = np.divide(res['_CTE_TP'], opportunities, out=np.zeros(self.max_time), where=det_valid)
        ass_a = np.divide(
            res['_CTE_AssSum'], res['_CTE_AssCount'], out=np.zeros(self.max_time), where=ass_valid,
        )
        errors = np.zeros(self.max_time)
        errors[det_valid & ass_valid] = 1 - np.sqrt(det_a[det_valid & ass_valid] * ass_a[det_valid & ass_valid])
        errors[det_valid & ~ass_valid] = 1 - det_a[det_valid & ~ass_valid]

        curve = np.cumsum(errors) / self.max_time
        res['CTE_Valid_Frames'] = int(det_valid.sum())
        res['CTE_GT_Dets'] = int(res['_CTE_GT_Dets'].sum())
        return self._set_curve_fields(res, curve[self.sample_times - 1])

    def _set_curve_fields(self, res, sample_values):
        for field, value in zip(self.point_fields, sample_values):
            res[field] = float(value)

        values = np.concatenate(([0.0], np.asarray(sample_values, dtype=float)))
        res[self.endpoint_field] = float(endpoint := values[-1])
        rate, drift = np.linalg.lstsq(self._trend_design, values[self._fit_mask] - endpoint, rcond=None)[0]
        res[self.rate_field], res[self.drift_field] = float(rate), float(drift)
        return res

    def _summary_row(self, results_):
        return [
            f'{float(results_[field]) if field == self.drift_field else 100 * float(results_[field]):1.5g}'
            for field in self.summary_fields
        ]
