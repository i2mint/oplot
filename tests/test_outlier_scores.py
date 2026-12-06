"""Tests for oplot.outlier_scores module"""

import pytest
import numpy as np
import matplotlib.pyplot as plt

from oplot.outlier_scores import (
    plot_scores_and_zones,
    sort_scores_truth,
    get_percentiles,
    get_confusion_zones_std,
)


class TestPlotScoresAndZones:
    """Tests for plot_scores_and_zones function"""

    def test_plot_scores_and_zones_basic(self):
        """Test plot_scores_and_zones with basic input"""
        scores = np.random.rand(100)
        zones = [0.3, 0.7, 0.9]
        plot_scores_and_zones(scores, zones)
        plt.close('all')

    def test_plot_scores_and_zones_with_title(self):
        """Test plot_scores_and_zones with title"""
        scores = np.random.rand(100)
        zones = [0.25, 0.5, 0.75]
        plot_scores_and_zones(scores, zones, title='Test Plot')
        plt.close('all')

    def test_plot_scores_and_zones_without_lines(self):
        """Test plot_scores_and_zones without zone lines"""
        scores = np.random.rand(100)
        zones = [0.3, 0.7]
        plot_scores_and_zones(scores, zones, lines=False)
        plt.close('all')

    def test_plot_scores_and_zones_with_box(self):
        """Test plot_scores_and_zones with custom box limits"""
        scores = np.random.rand(100)
        zones = [0.3, 0.7, 0.9]
        plot_scores_and_zones(scores, zones, box=(0, 100, 0, 1))
        plt.close('all')


class TestSortScoresTruth:
    """Tests for sort_scores_truth function"""

    def test_sort_scores_truth_basic(self):
        """Test sort_scores_truth with basic input"""
        scores = np.array([0.3, 0.1, 0.9, 0.5])
        truth = np.array([0, 1, 1, 0])
        sorted_scores, sorted_truth = sort_scores_truth(scores, truth)

        # Check that scores are sorted
        assert np.all(sorted_scores[:-1] <= sorted_scores[1:])
        # Check that truth array is aligned
        assert len(sorted_scores) == len(sorted_truth)

    def test_sort_scores_truth_preserves_alignment(self):
        """Test that sort_scores_truth preserves score-truth alignment"""
        scores = np.array([0.8, 0.2, 0.5])
        truth = np.array([1, 0, 1])
        sorted_scores, sorted_truth = sort_scores_truth(scores, truth)

        # Manually verify alignment
        # 0.2 (index 1) -> truth 0
        # 0.5 (index 2) -> truth 1
        # 0.8 (index 0) -> truth 1
        expected_truth = np.array([0, 1, 1])
        np.testing.assert_array_equal(sorted_truth, expected_truth)


class TestGetPercentiles:
    """Tests for get_percentiles function"""

    def test_get_percentiles_basic(self):
        """Test get_percentiles with basic input"""
        arr = [1, 2, 3, 4]
        result = get_percentiles(arr, n_percentiles=2)
        assert len(result) == 2
        assert result[0] <= result[1]

    def test_get_percentiles_doctest_examples(self):
        """Test get_percentiles matches doctest examples"""
        arr = [1, 2, 3, 4]

        # Test from docstring
        np.testing.assert_array_equal(get_percentiles(arr, n_percentiles=1), [3])
        np.testing.assert_array_equal(get_percentiles(arr, n_percentiles=2), [2, 3])
        np.testing.assert_array_equal(get_percentiles(arr, n_percentiles=3), [2, 3, 4])

    def test_get_percentiles_with_interpolation(self):
        """Test get_percentiles when interpolation is needed"""
        arr = [1, 2, 3, 4]
        result = get_percentiles(arr, n_percentiles=5)
        assert len(result) == 5
        # Should be interpolated values
        assert result[0] > arr[0]


class TestGetConfusionZonesStd:
    """Tests for get_confusion_zones_std function"""

    def test_get_confusion_zones_std_basic(self):
        """Test get_confusion_zones_std with basic input"""
        scores = np.random.normal(0, 1, 100)
        truth = np.array([0] * 50 + [1] * 50)
        zones = get_confusion_zones_std(scores, truth, n_zones=5)

        assert len(zones) == 5
        # Zones should be increasing
        assert np.all(zones[:-1] <= zones[1:])

    def test_get_confusion_zones_std_without_truth(self):
        """Test get_confusion_zones_std without truth array"""
        scores = np.random.normal(0, 1, 100)
        zones = get_confusion_zones_std(scores, n_zones=4)

        assert len(zones) == 4
        assert np.all(zones[:-1] <= zones[1:])

    def test_get_confusion_zones_std_custom_std_per_zone(self):
        """Test get_confusion_zones_std with custom std_per_zone"""
        scores = np.random.normal(0, 1, 100)
        zones = get_confusion_zones_std(scores, n_zones=3, std_per_zone=1.0)

        assert len(zones) == 3


class TestOutlierScoresFixes:
    """Regressions for i2mint/oplot#5."""

    def test_confusion_zones_percentiles_with_overlap_and_unequal_counts(self):
        from oplot.outlier_scores import get_confusion_zones_percentiles

        rng = np.random.default_rng(0)
        scores = np.concatenate([rng.normal(0, 1, 50), rng.normal(2, 1, 20)])
        truth = np.r_[np.zeros(50), np.ones(20)]
        zones = get_confusion_zones_percentiles(scores, truth, n_percentiles=4)
        assert list(zones) == sorted(zones)
        assert zones[0] >= scores[truth == 1].min()
        assert zones[-1] <= scores[truth == 0].max()

    def test_find_prop_markers_without_normal_samples(self):
        from oplot.outlier_scores import find_last_normal_idx, find_prop_markers

        assert find_last_normal_idx(np.array([1, 1, 1])) == -1
        assert len(find_prop_markers(np.array([1, 2, 3]), np.array([1, 1, 1]))) == 0


class TestOutlierScoresSemantics:
    """Decisions of i2mint/oplot#13."""

    def test_get_percentiles_with_one_score_repeats_it(self):
        from oplot.outlier_scores import get_percentiles

        assert list(get_percentiles([5.0], n_percentiles=3)) == [5.0, 5.0, 5.0]
        assert list(get_percentiles([5.0], n_percentiles=1)) == [5.0]
        with pytest.raises(ValueError):
            get_percentiles([], n_percentiles=2)

    def test_find_prop_markers_ignores_the_order_inside_a_tie(self):
        from oplot.outlier_scores import find_prop_markers

        scores = [1, 2, 2, 2, 3, 4]
        base = find_prop_markers(scores, [0, 0, 1, 0, 1, 1], ratio_markers=(1, 0.8, 0.6))
        for truth in ([0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 1, 0, 1, 1]):
            assert list(find_prop_markers(scores, truth, ratio_markers=(1, 0.8, 0.6))) == list(base)

    def test_a_ratio_dropping_past_several_markers_uses_one_threshold_each(self):
        from oplot.outlier_scores import find_prop_markers

        out = find_prop_markers(
            [1, 2, 3, 4, 5],
            [0, 1, 1, 1, 0],
            ratio_markers=(1, 0.75, 0.5),
            add_full_out_zone=False,
        )
        # at score 2 the ratio is 0.5: below 1 and below 0.75 at once
        assert list(out) == [2, 2, 3]

    def test_find_prop_markers_stays_below_the_markers_it_reaches(self):
        from oplot.outlier_scores import find_prop_markers

        out = find_prop_markers([1, 2, 3], [0, 0, 0], ratio_markers=(0.5,), add_full_out_zone=False)
        assert len(out) == 0  # the proportion stays at 1: no marker is reached

    def test_std_zones_start_at_the_normal_mean(self):
        from oplot.outlier_scores import get_confusion_zones_std

        scores = np.array([1.0, 2.0, 3.0, 10.0])
        zones = get_confusion_zones_std(scores, [0, 0, 0, 1], n_zones=3, std_per_zone=1.0)
        assert zones[0] == pytest.approx(2.0)  # the mean of the normal scores
        assert zones[1] - zones[0] == pytest.approx(np.std([1.0, 2.0, 3.0]))

    def test_percentile_zones_use_the_more_numerous_class_of_the_confused_zone(self):
        from oplot.outlier_scores import get_confusion_zones_percentiles

        scores = np.array([1, 2, 3, 3.5, 4, 5, 6, 6.5, 7.0])
        truth = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0])
        # confused zone [3.5, 7]: 4 normal scores in it (4, 5, 6, 7) against 2 anomalies
        assert list(get_confusion_zones_percentiles(scores, truth, n_percentiles=3)) == [
            3.5,
            5.0,
            6.0,
            7.0,
        ]
        # classes that do not overlap: the gap between them
        apart = get_confusion_zones_percentiles(scores, (scores > 4).astype(int), n_percentiles=3)
        assert tuple(apart) == (4.0, 5.0)

    def test_get_percentiles_needs_a_positive_count(self):
        from oplot.outlier_scores import get_percentiles

        with pytest.raises(ValueError, match="n_percentiles"):
            get_percentiles([1.0, 2.0], n_percentiles=0)
