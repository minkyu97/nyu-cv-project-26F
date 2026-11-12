import unittest

import numpy as np

from diagnose import compare_frame, summarize
from evaluate import masked_idf1, per_frame_nms


class DetectorAuditTest(unittest.TestCase):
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
