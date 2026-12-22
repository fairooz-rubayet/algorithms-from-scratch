"""Tests for DBSCAN clustering."""
import math
import random
import time

import pytest

from dbscan import DBSCAN, cluster_stats, dbscan_naive


def blobs(seed=1, per=50, centers=((0.0, 0.0), (6.0, 0.0), (3.0, 5.0)), spread=0.6):
    rng = random.Random(seed)
    pts, truth = [], []
    for ci, (cx, cy) in enumerate(centers):
        for _ in range(per):
            pts.append((rng.gauss(cx, spread), rng.gauss(cy, spread)))
            truth.append(ci)
    return pts, truth


def majority_purity_ok(truth, labels, min_frac=0.9):
    seen = {}
    for t in sorted(set(truth)):
        labs = [labels[i] for i in range(len(truth)) if truth[i] == t]
        best = max(set(labs), key=labs.count)
        if labs.count(best) / len(labs) < min_frac:
            return False
        if best in seen.values():
            return False
        seen[t] = best
    return True


class TestRecovery:
    def test_separated_blobs(self):
        pts, truth = blobs()
        labels = DBSCAN(eps=0.9, min_samples=5).fit_predict(pts)
        stats = cluster_stats(labels)
        assert stats["n_clusters"] == 3
        assert majority_purity_ok(truth, labels)

    def test_far_outlier_is_noise(self):
        pts, _ = blobs(per=30)
        pts.append((100.0, 100.0))
        labels = DBSCAN(eps=0.9, min_samples=5).fit_predict(pts)
        assert labels[-1] == -1

    def test_moons_two_clusters(self):
        rng = random.Random(3)
        pts, truth = [], []
        per = 60
        for i in range(per):
            ang = math.pi * i / (per - 1)
            pts.append((2 * math.cos(ang) + rng.gauss(0, 0.03),
                        2 * math.sin(ang) + rng.gauss(0, 0.03)))
            truth.append(0)
        for i in range(per):
            ang = math.pi + math.pi * i / (per - 1)
            pts.append((2 + 2 * math.cos(ang) + rng.gauss(0, 0.03),
                        -0.8 + 2 * math.sin(ang) + rng.gauss(0, 0.03)))
            truth.append(1)
        labels = DBSCAN(eps=0.45, min_samples=4).fit_predict(pts)
        assert cluster_stats(labels)["n_clusters"] == 2
        assert majority_purity_ok(truth, labels)

    def test_ring_and_center(self):
        rng = random.Random(4)
        pts, truth = [], []
        for i in range(80):
            ang = 2 * math.pi * i / 80
            pts.append((3 * math.cos(ang) + rng.gauss(0, 0.05),
                        3 * math.sin(ang) + rng.gauss(0, 0.05)))
            truth.append(0)
        for _ in range(25):
            pts.append((rng.gauss(0, 0.25), rng.gauss(0, 0.25)))
            truth.append(1)
        labels = DBSCAN(eps=0.6, min_samples=4).fit_predict(pts)
        assert cluster_stats(labels)["n_clusters"] == 2
        assert majority_purity_ok(truth, labels)


class TestParameters:
    def test_eps_too_small_all_noise(self):
        pts = [(float(i), 0.0) for i in range(10)]  # spacing 1.0
        labels = DBSCAN(eps=0.1, min_samples=2).fit_predict(pts)
        assert all(l == -1 for l in labels)

    def test_eps_huge_one_cluster(self):
        pts, _ = blobs(per=20)
        labels = DBSCAN(eps=100.0, min_samples=5).fit_predict(pts)
        assert cluster_stats(labels)["n_clusters"] == 1
        assert all(l == 0 for l in labels)

    def test_invalid_params_rejected(self):
        with pytest.raises(ValueError):
            DBSCAN(eps=-0.1)
        with pytest.raises(ValueError):
            DBSCAN(min_samples=0)


class TestEquivalenceWithNaive:
    @pytest.mark.parametrize("seed", range(20))
    def test_labels_identical(self, seed):
        rng = random.Random(7000 + seed)
        pts = [(rng.gauss(0, 2), rng.gauss(0, 2)) for _ in range(80)]
        fast = DBSCAN(eps=1.1, min_samples=4).fit_predict(pts)
        slow = dbscan_naive(pts, eps=1.1, min_samples=4)
        assert fast == slow

    def test_no_kdtree_flag_matches(self):
        pts, _ = blobs(seed=8, per=40)
        a = DBSCAN(eps=0.9, min_samples=5, use_kdtree=True).fit_predict(pts)
        b = DBSCAN(eps=0.9, min_samples=5, use_kdtree=False).fit_predict(pts)
        assert a == b


class TestEdgeCases:
    def test_empty(self):
        assert DBSCAN().fit_predict([]) == []
        assert dbscan_naive([], 0.5, 5) == []

    def test_single_point(self):
        assert DBSCAN(eps=0.5, min_samples=1).fit_predict([(0.0, 0.0)]) == [0]
        assert DBSCAN(eps=0.5, min_samples=2).fit_predict([(0.0, 0.0)]) == [-1]

    def test_min_samples_one_separate_clusters(self):
        pts = [(0.0, 0.0), (5.0, 5.0), (10.0, 0.0)]
        labels = DBSCAN(eps=0.5, min_samples=1).fit_predict(pts)
        assert labels == [0, 1, 2]

    def test_eps_zero_duplicates_cluster(self):
        pts = [(0.0, 0.0), (0.0, 0.0), (5.0, 5.0)]
        labels = DBSCAN(eps=0.0, min_samples=2).fit_predict(pts)
        assert labels[0] == labels[1] == 0
        assert labels[2] == -1

    def test_determinism(self):
        pts, _ = blobs(seed=12)
        a = DBSCAN(eps=0.9, min_samples=5).fit_predict(pts)
        b = DBSCAN(eps=0.9, min_samples=5).fit_predict(pts)
        assert a == b

    def test_core_mask(self):
        pts, _ = blobs(per=30)
        pts.append((50.0, 50.0))
        model = DBSCAN(eps=0.9, min_samples=5).fit(pts)
        assert model.core_sample_mask_[-1] is False
        assert any(model.core_sample_mask_[:-1])

    def test_labels_attribute_matches_fit_predict(self):
        pts, _ = blobs(seed=6, per=25)
        model = DBSCAN(eps=0.9, min_samples=5)
        assert model.fit_predict(pts) == model.labels_


class TestPerformance:
    def test_10000_points_kdtree(self):
        pts, _ = blobs(seed=21, per=2500,
                       centers=((0, 0), (20, 0), (10, 18), (30, 18)), spread=2.0)
        t0 = time.perf_counter()
        labels = DBSCAN(eps=1.3, min_samples=5).fit_predict(pts)
        elapsed = time.perf_counter() - t0
        assert cluster_stats(labels)["n_clusters"] == 4
        assert elapsed < 15.0
