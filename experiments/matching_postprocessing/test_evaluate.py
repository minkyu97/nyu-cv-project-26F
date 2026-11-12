import unittest

import numpy as np

from evaluate import qe, top_crop_distances, tracklet_features
from fusion import fuse, gallery_density


class MatchingVariantsTest(unittest.TestCase):
    def test_fusion_is_a_weighted_cosine(self):
        a, b = np.eye(2), np.array([[0.6, 0.8], [0.0, 1.0]])
        fused = fuse(a, b, 0.25)
        np.testing.assert_allclose(fused @ fused.T, 0.25 * (a @ a.T) + 0.75 * (b @ b.T))

    def test_gallery_density_excludes_same_camera_and_handles_short_neighborhoods(self):
        gallery = np.array([[1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
        cameras = np.array(["a", "a", "b", "c"])
        np.testing.assert_allclose(gallery_density(gallery, cameras, 1), [0.6, 0.6, 0.8, 0.8])
        np.testing.assert_allclose(gallery_density(gallery, cameras, 10), [0.3, 0.3, 2 / 3, 0.8 / 3])
        np.testing.assert_array_equal(gallery_density(gallery, np.array(["a"] * 4), 2), np.zeros(4))

    def test_cross_camera_qe_ignores_ineligible_neighbors(self):
        query = np.array([[1.0, 0.0], [1.0, 0.0]])
        gallery = np.array([[1.0, 0.0], [0.6, 0.8]])
        eligible = np.array([[False, True], [False, False]])
        expected = qe(query[:1], gallery[1:], k=1, alpha=1)[0]
        actual = qe(query, gallery, k=5, alpha=1, eligible=eligible)
        np.testing.assert_allclose(actual, [expected, query[1]])

    def test_top_crops_uses_each_tracklets_available_crops(self):
        query = np.array([[1.0, 0.0], [0.0, 1.0]])
        gallery = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
        groups = {("c006", 1): [0, 1], ("c007", 1): [2]}
        np.testing.assert_allclose(top_crop_distances(query, groups, gallery, k=1), [[-1, -0.6], [-1, -0.8]])
        np.testing.assert_allclose(top_crop_distances(query, groups, gallery, k=5), [[-0.5, -0.6], [-0.5, -0.8]])

    def test_uniform_pool_changes_gallery_but_keeps_single_photo_query(self):
        index = [dict(cam="c006", tid=1, frame=f, box=[0, 0, w, 1])
                 for f, w in ((3, 2), (1, 1))]
        crops = np.eye(2)
        tracklets, query, gallery = tracklet_features(index, crops, area_weighted=False)
        baseline = tracklet_features(index, crops)
        self.assertEqual(tracklets, baseline[0])
        np.testing.assert_array_equal(query, [[1, 0]])
        np.testing.assert_array_equal(query, baseline[1])
        np.testing.assert_allclose(gallery, [[2**-0.5, 2**-0.5]])
        np.testing.assert_allclose(baseline[2], [[2 / np.sqrt(5), 1 / np.sqrt(5)]])


if __name__ == "__main__":
    unittest.main()
