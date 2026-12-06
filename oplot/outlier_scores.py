"""Visualizing various regions in a list of scores. E.g. adding colored regions
corresponding to percentiles to a timeline of outlier scores"""

import numpy as np
import matplotlib.pyplot as plt


# The code bellow is intended to add some visual interpretation to outliers scores display on a timeline
# See: https://www.dropbox.com/s/g6lxxovop3sibto/013-outlier_scores_functions.ipynb?dl=0
# for a demo of usage


def sort_scores_truth(scores, truth):
    """
    Sort the aligned scores and truth arrays from lowest to largest
    """

    # scores + index pairs
    z = list(enumerate(scores))
    z.sort(key=lambda x: x[1])
    sorted_scores = np.array([score[1] for score in z])
    sorted_truth = np.array([truth[score[0]] for score in z])
    return sorted_scores, sorted_truth


def get_confused_part(sorted_scores, sorted_truth):
    """
    Return the scores in the confused zone, i.e. scores whose range of values contains normal and anormal samples.

    :param sorted_scores: an array of outlier scores, higher is more abnormal
    :param sorted_truth:  an array of 0 for normal and 1 for abnormal
    :return: an array of scores
    """

    max_zero = np.max(sorted_scores[sorted_truth == 0])
    min_one = np.min(sorted_scores[sorted_truth == 1])
    confused_mask = (sorted_scores < max_zero) & (sorted_scores > min_one)
    confused_part = sorted_scores[confused_mask]
    return confused_part


def find_last_normal_idx(sorted_truth):
    """
    Return the index of the last 0 in the sorted_truth array

    :param sorted_truth: an array of 0 or 1
    :return: an int, the last idx of a 0 in sorted_truth, or -1 if there is none

    >>> find_last_normal_idx(np.array([0, 1, 0, 1, 1]))
    2
    >>> find_last_normal_idx(np.array([1, 1]))
    -1
    """

    if sorted_truth[-1] == 0:
        return len(sorted_truth) - 1
    elif not np.any(sorted_truth == 0):
        return -1  # no normal sample at all
    else:
        return int(len(sorted_truth) - np.argmax(np.diff(sorted_truth)[::-1]) - 2)


def find_prop_markers(
    sorted_scores, sorted_truth, ratio_markers=(1, 0.75, 0.5), add_full_out_zone=True
):
    """
    Find the score thresholds starting at which the proportion of n_normal / n_total
    is below the values in ratio_markers. If the proportion is never reached, the
    proportions are skipped and the thresholds array is shorter than the ratio_markers tuple.
    If add_full_out_zone is set to True, the zone where all scores are from abnormal sound is added and
    any zone above that one is removed.

    The proportion is measured at a score, counting every sample with that score or a
    lower one, so tied scores give the same thresholds whatever their order. A
    proportion that falls below several markers at once gives that score once per
    marker, so thresholds line up with ratio_markers (with ``add_full_out_zone``, the
    last threshold may repeat one of them). Scores must be sorted and free of NaN.

    >>> scores = [1, 2, 3, 4]
    >>> find_prop_markers(scores, [0, 0, 1, 1], ratio_markers=(1, 0.75, 0.5), add_full_out_zone=False)
    array([3, 3])
    >>> find_prop_markers(scores, [0, 0, 1, 1], ratio_markers=(1, 0.75, 0.5))
    array([2])

    Ties: the order of equally scored samples does not matter.

    >>> a = find_prop_markers([1, 2, 2, 3], [0, 0, 1, 1], ratio_markers=(1, 0.7))
    >>> b = find_prop_markers([1, 2, 2, 3], [0, 1, 0, 1], ratio_markers=(1, 0.7))
    >>> bool((a == b).all())
    True
    """

    sorted_scores = np.asarray(sorted_scores)
    sorted_truth = np.asarray(sorted_truth)
    if not np.any(sorted_truth == 0):
        return sorted_scores[:0]  # no normal sample: no proportion to track
    n = len(sorted_scores)
    stop_at_idx = find_last_normal_idx(sorted_truth) if add_full_out_zone else n - 1
    while (
        stop_at_idx < n - 1
        and sorted_scores[stop_at_idx + 1] == sorted_scores[stop_at_idx]
    ):
        stop_at_idx += 1  # a tie is never cut in the middle
    ratios = np.cumsum(sorted_truth == 0) / np.arange(1, n + 1)
    thresholds = []
    marker_idx = 0
    for idx in range(stop_at_idx + 1):
        if idx < n - 1 and sorted_scores[idx] == sorted_scores[idx + 1]:
            continue  # inside a tie: the ratio is only meaningful after the last tied sample
        while (
            marker_idx < len(ratio_markers) and ratios[idx] < ratio_markers[marker_idx]
        ):
            thresholds.append(idx)
            marker_idx += 1
        if marker_idx == len(ratio_markers):
            break
    if add_full_out_zone:
        thresholds.append(stop_at_idx)
    return sorted_scores[np.array(thresholds, dtype=int)]


def get_percentiles(scores, n_percentiles):
    """
    A function computing the n_percentiles of scores. If n_percentiles is larger than
    len(scores), the scores are interpolated.

    >>> arr = [1, 2, 3, 4]
    >>> get_percentiles(arr, n_percentiles=1)
    array([3])
    >>> get_percentiles(arr, n_percentiles=2)
    array([2, 3])
    >>> get_percentiles(arr, n_percentiles=3)
    array([2, 3, 4])
    >>> get_percentiles(arr, n_percentiles=4)
    array([1, 2, 3, 4])
    >>> get_percentiles(arr, n_percentiles=5)
    array([1.5, 2. , 2.5, 3. , 3.5])
    >>> get_percentiles(arr, n_percentiles=6)
    array([1.5, 2. , 2.5, 3. , 3.5, 4. ])
    >>> get_percentiles(arr, n_percentiles=7)
    array([1. , 1.5, 2. , 2.5, 3. , 3.5, 4. ])

    A single score has nothing to interpolate: it is repeated.

    >>> get_percentiles([5], n_percentiles=3)
    array([5, 5, 5])
    """

    if n_percentiles < 1:
        raise ValueError(f"n_percentiles must be >= 1, got {n_percentiles}")
    sorted_scores = np.sort(scores)
    n_scores = len(sorted_scores)
    if n_scores == 0:
        raise ValueError("get_percentiles needs at least one score")
    diff = n_percentiles - n_scores
    if diff > 0 and n_scores == 1:  # nothing to interpolate between
        return np.repeat(sorted_scores, n_percentiles)
    if diff > 0:
        n_refine = int(np.ceil(diff / (n_scores - 1)))
        scores_steps = [i / (n_refine + 1) for i in np.diff(sorted_scores)]
        extended_scores = []
        for score, step in zip(sorted_scores, scores_steps):
            extended_scores.extend([score + step * i for i in range(n_refine + 1)])
        extended_scores.append(sorted_scores[-1])
        sorted_scores = np.array(extended_scores)
    n_scores = len(sorted_scores)
    percentiles_idx = np.array(
        [int(n_scores / (n_percentiles + 1) * i) for i in range(1, n_percentiles + 1)]
    )
    return sorted_scores[percentiles_idx]


# to use on train data
def get_confusion_zones_percentiles(scores, truth, n_percentiles=1):
    """
    Get the boundaries of percentile zones inside the confused zone, i.e. the scores
    between the lowest anomaly score and the highest normal score.

    When the classes do not overlap, the gap ``(max_normal, min_anomaly)`` is returned
    (as a tuple, like the ``n_percentiles == 1`` case; otherwise an array).
    Otherwise the percentiles are those of whichever class (normal or anomaly) has
    more samples in the confused zone (a tie in the counts uses the anomaly scores), and the zone's two ends are
    always included.

    :param scores: an array of outlier scores
    :param truth: an array of 0 for normal and 1 for abnormal
    :param n_percentiles: the number of percentiles required
    :return: an array of scores marking the boundary of the percentile zones
    """

    scores = np.array(scores)
    truth = np.array(truth)
    scores_normal = scores[truth == 0]
    scores_anomaly = scores[truth == 1]
    max_normal = np.max(scores_normal)
    min_anomaly = np.min(scores_anomaly)
    if max_normal < min_anomaly:
        return (max_normal, min_anomaly)
    elif n_percentiles == 1:
        return (min_anomaly, max_normal)
    else:
        confused_normal_scores = scores_normal[
            (min_anomaly <= scores_normal) & (scores_normal <= max_normal)
        ]
        confused_anomaly_scores = scores_anomaly[
            (min_anomaly <= scores_anomaly) & (scores_anomaly <= max_normal)
        ]
        if len(confused_normal_scores) > len(confused_anomaly_scores):
            most_numerous = confused_normal_scores
        else:
            most_numerous = confused_anomaly_scores
        percentiles = list(get_percentiles(most_numerous, n_percentiles - 1))
        if not max_normal in percentiles:
            percentiles.append(max_normal)
        if not min_anomaly in percentiles:
            percentiles.append(min_anomaly)
        percentiles.sort()
    return np.array(percentiles)


def get_confusion_zones_std(scores, truth=None, n_zones=6, std_per_zone=0.5):
    """
    Get a list of zones boundaries based on the standard deviation of the normal scores

    The first boundary is the mean of the normal scores, then one every
    ``std_per_zone`` standard deviations above it. That is intended: :func:`plot_scores_and_zones` paints scores at or below ``zones[0]``
    green, so the green region is the lower, more clearly normal half of the normal
    scores, and the shade shifts to red as scores climb above the mean.

    :param scores: an array of outlier scores
    :param truth: an array of 0 for normal and 1 for abnormal
    :param n_zones: the number of zones required
    :param std_per_zone: the number of standard deviation per zone
    :return: an array of scores marking the boundary of the percentile zones
    """

    scores = np.array(scores)
    if truth is None:
        truth = np.zeros(len(scores))
    else:
        truth = np.array(truth)
    normal_scores = scores[truth == 0]
    std = np.std(normal_scores)
    mean = np.mean(normal_scores)

    zones = np.array([mean + i * std * std_per_zone for i in range(n_zones)])
    return zones


def plot_scores_and_zones(scores, zones, box=None, title=None, lines=True):
    """
    Plot the scores on a timeline with color according to which zone they belong too, green under the first
    value in zones, red above the last and a shade from green to red.

    :param scores: an array of scores
    :param zones: the limit of the zones
    :param box: limits to display the plot
    :param title: name of the plot
    :param lines: whether to show lines at the limit of the zones
    :return:
    """

    fig, ax = plt.subplots()
    if title:
        ax.set_title(title)
    scores = np.array(scores)

    # plotting all the green points:
    indices = np.arange(0, len(scores))
    green_mask = scores <= zones[0]
    green_scores = scores[green_mask]
    green_idx = indices[green_mask]

    red_mask = scores >= zones[-1]
    red_scores = scores[red_mask]
    red_idx = indices[red_mask]

    green_red_idx = np.concatenate((red_idx, green_idx))
    yellow_idx = indices[
        np.logical_and(np.logical_not(red_mask), np.logical_not(green_mask))
    ]
    yellow_scores = scores[yellow_idx]

    ax.scatter(x=green_idx, y=green_scores, c="g")
    # plotting all the red points:
    ax.scatter(x=red_idx, y=red_scores, c="r")

    # plotting everything in between:
    if len(zones) > 2:
        color = []
        # labels = [100 * 1 / (i + 1) for i in range(len(zones))]
        for score in yellow_scores:
            color.append(np.argmin(zones < score))
    else:
        color = yellow_scores
    if lines:
        for zone in zones:
            ax.axhline(zone, color="b", lw=0.08, alpha=1)

    ax.scatter(x=yellow_idx, y=yellow_scores, c=color, cmap="Wistia")
    if box is None:
        min_ = np.min(scores)
        max_ = np.max(scores)
        diff = max_ - min_
        box = (0, len(scores), min_ - 0.05 * diff, max_ + 0.05 * diff)
    ax.axis(box)
