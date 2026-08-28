import numpy as np
import pytest

import trackeval


def _make_data(mot_confs=None):
    gt_data = {
        'categories': [{'id': 1, 'name': 'pedestrian'}],
        'videos': [{'id': 1, 'name': 'sequence', 'width': 20, 'height': 20, 'length': 2}],
        'annotations': [{
            'id': 1,
            'video_id': 1,
            'category_id': 1,
            'iscrowd': 0,
            'bboxes': [[0, 0, 10, 10], [1, 1, 10, 10]],
            'areas': [100, 100],
            'mot_confs': mot_confs or [1, 1],
        }],
    }
    tracker_results = [{
        'video_id': 1,
        'category_id': 1,
        'score': 0.9,
        'bboxes': [[0, 0, 10, 10], [1, 1, 10, 10]],
    }]
    return gt_data, tracker_results


def _make_dataset(gt_data, tracker_results):
    config = {'IOU_TYPE': 'bbox', 'PRINT_CONFIG': False}
    return trackeval.datasets.YouTubeVIS(config, gt_data, {'tracker': tracker_results})


def test_youtube_vis_bbox_in_memory():
    gt_data, tracker_results = _make_data()
    dataset = _make_dataset(gt_data, tracker_results)

    sequence_data = dataset.get_preprocessed_sequence_data('tracker', 'pedestrian')
    data = sequence_data['sequence']
    sequence_results, combined = trackeval.evaluate_sequence_data(
        sequence_data,
        [
            trackeval.metrics.HOTA(),
            trackeval.metrics.CLEAR({'PRINT_CONFIG': False}),
            trackeval.metrics.Identity({'PRINT_CONFIG': False}),
        ],
    )

    assert 'id' not in tracker_results[0]
    assert np.allclose(data['similarity_scores'], np.ones((2, 1, 1)))
    assert np.allclose(sequence_results['sequence']['HOTA']['HOTA'], 1.0)
    assert np.allclose(combined['HOTA']['HOTA'], 1.0)
    assert combined['CLEAR']['MOTA'] == 1.0
    assert combined['Identity']['IDF1'] == 1.0


def test_youtube_vis_bbox_ignores_zero_marked_gt():
    gt_data, tracker_results = _make_data(mot_confs=[1, 0])
    dataset = _make_dataset(gt_data, tracker_results)

    raw_data = dataset.get_raw_seq_data('tracker', 'sequence')
    data = dataset.get_preprocessed_seq_data(raw_data, 'pedestrian')

    assert data['num_gt_dets'] == 1
    assert data['num_tracker_dets'] == 2
    assert raw_data['similarity_scores'][1].shape == (0, 1)


def test_youtube_vis_bbox_drops_empty_gt_track():
    gt_data, _ = _make_data(mot_confs=[0, 0])
    dataset = _make_dataset(gt_data, [])

    sequence_data = dataset.get_preprocessed_sequence_data('tracker', 'pedestrian')
    data = sequence_data['sequence']
    _, combined = trackeval.evaluate_sequence_data(
        sequence_data,
        [trackeval.metrics.TrackMAP({
            'PRINT_CONFIG': False,
            'USE_AREA_RANGES': False,
            'USE_TIME_RANGES': False,
        })],
    )

    assert data['num_gt_dets'] == 0
    assert data['num_gt_ids'] == 0
    assert data['gt_track_ids'] == []
    assert data['gt_tracks'] == []
    assert np.all(combined['TrackMAP']['AP_all'] == -1)


def test_youtube_vis_bbox_drops_empty_tracker_track():
    gt_data, _ = _make_data()
    tracker_results = [{
        'video_id': 1,
        'category_id': 1,
        'score': 0.9,
        'bboxes': [None, None],
    }]
    dataset = _make_dataset(gt_data, tracker_results)

    data = dataset.get_preprocessed_sequence_data('tracker', 'pedestrian')['sequence']

    assert data['num_tracker_dets'] == 0
    assert data['num_tracker_ids'] == 0
    assert data['dt_track_ids'] == []
    assert data['dt_tracks'] == []
    assert len(data['dt_track_scores']) == 0


def test_youtube_vis_mask_accepts_compressed_rle():
    mask_utils = pytest.importorskip('pycocotools.mask')
    mask = np.ones((4, 5), dtype=np.uint8, order='F')
    encoded = mask_utils.encode(mask)
    rle = {'size': encoded['size'], 'counts': encoded['counts'].decode('ascii')}
    gt_data = {
        'categories': [{'id': 1, 'name': 'object'}],
        'videos': [{'id': 1, 'name': 'sequence', 'width': 5, 'height': 4, 'length': 1}],
        'annotations': [{
            'id': 1,
            'video_id': 1,
            'category_id': 1,
            'iscrowd': 0,
            'segmentations': [rle],
            'areas': [20],
        }],
    }
    tracker_results = [{
        'video_id': 1,
        'category_id': 1,
        'score': 0.9,
        'segmentations': [rle],
    }]
    dataset = trackeval.datasets.YouTubeVIS(
        {'IOU_TYPE': 'mask', 'PRINT_CONFIG': False}, gt_data, {'tracker': tracker_results},
    )

    data = dataset.get_preprocessed_sequence_data('tracker', 'object')['sequence']

    assert data['similarity_scores'][0][0, 0] == 1.0
