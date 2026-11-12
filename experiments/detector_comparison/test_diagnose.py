import unittest

import numpy as np

from diagnose import compare_frame, summarize
from evaluate import masked_idf1, per_frame_nms, soft_nms, track_detections


class DetectorAuditTest(unittest.TestCase):
    def test_soft_nms_decays_scores_only_within_the_same_frame(self):
        raw = np.array([[1, 0, 0, 10, 10, 0.9, 2],
                        [1, 3, 0, 10, 10, 0.4, 2],
                        [2, 3, 0, 10, 10, 0.4, 2]])
        before = raw.copy()
        expected = 0.4 * np.exp(-((70 / 130) ** 2) / 0.5)
        np.testing.assert_allclose(soft_nms(raw, 0.5)[:, 5], [0.9, expected, 0.4])
        np.testing.assert_array_equal(raw, before)
        np.testing.assert_array_equal(soft_nms(raw, 0.1), raw[[0, 2]])
        self.assertEqual(soft_nms(raw[:0], 0.3).shape, (0, 7))

    def test_new_track_threshold_controls_admission(self):
        boxes = np.array([[f, 0, 0, 10, 10, 0.4, 2] for f in (1, 2, 3)], dtype=np.float32)
        self.assertEqual(len(track_detections(boxes, 3)), 3)
        self.assertEqual(len(track_detections(boxes, 3, new_track_thresh=0.45)), 0)

    def test_extra_track_and_id_switch_are_distinct(self):
        gt = np.array([[f, 124, 0, 0, 10, 10] for f in (1, 2, 3)])
        boxes = np.array([[f, 0, 0, 10, 10, 0.9, 2] for f in (1, 2, 3)])
        tracks = np.array([
            [1, 10, 0, 0, 10, 10, 0.9, 2],
            [1, 30, 3, 0, 10, 10, 0.3, 2],
            [2, 20, 0, 0, 10, 10, 0.9, 2],
        ])
        report, events = summarize(boxes, gt, tracks, boxes)
        self.assertEqual(report["post_nms_recall_at_025"], 1)
        self.assertEqual(report["num_misses"], 1)
        self.assertEqual(report["num_false_positives"], 1)
        self.assertEqual(report["extra_tracks"][0]["nearest_gt_counts"], {124: 1})
        self.assertEqual(report["switches"], [dict(gt_id=124, frame=2, before=10, after=20)])
        self.assertEqual(report["idf1"], masked_idf1(tracks, gt))
        frame = compare_frame(1, 124, gt, {"detector": (boxes, tracks, events)})
        self.assertEqual([row["status"] for row in frame["models"]["detector"]["tracks"]], ["matched", "metric FP"])

    def test_nms_changes_overlap_cutoff_without_mixing_frames(self):
        raw = np.array([[f, x, 0, 10, 10, score, 2]
                        for f in (1, 2) for x, score in ((0, 0.9), (3, 0.3))], dtype=np.float32)
        np.testing.assert_array_equal(per_frame_nms(raw), raw)
        np.testing.assert_array_equal(per_frame_nms(raw, 0.5), raw[[0, 2]])


if __name__ == "__main__":
    unittest.main()
