# oplot.outlier_scores

Visualizing various regions in a list of scores. E.g. adding colored regions
corresponding to percentiles to a timeline of outlier scores

### Functions

| [`find_last_normal_idx`](#oplot.outlier_scores.find_last_normal_idx)(sorted_truth)               | Return the index of the last 0 in the sorted_truth array                                                                                                                  |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`find_prop_markers`](#oplot.outlier_scores.find_prop_markers)(sorted_scores, sorted_truth)   | Find the score thresholds starting at which the proportion of n_normal / n_total is below the values in ratio_markers.                                                    |
| [`get_confused_part`](#oplot.outlier_scores.get_confused_part)(sorted_scores, sorted_truth)   | Return the scores in the confused zone, i.e. scores whose range of values contains normal and anormal samples.                                                            |
| [`get_confusion_zones_percentiles`](#oplot.outlier_scores.get_confusion_zones_percentiles)(scores, truth)   | Get the boundaries of percentile zones inside the confused zone, i.e. the scores between the lowest anomaly score and the highest normal score.                           |
| [`get_confusion_zones_std`](#oplot.outlier_scores.get_confusion_zones_std)(scores[, truth, ...])    | Get a list of zones boundaries based on the standard deviation of the normal scores                                                                                       |
| [`get_percentiles`](#oplot.outlier_scores.get_percentiles)(scores, n_percentiles)           | A function computing the n_percentiles of scores.                                                                                                                         |
| [`plot_scores_and_zones`](#oplot.outlier_scores.plot_scores_and_zones)(scores, zones[, box, ...]) | Plot the scores on a timeline with color according to which zone they belong too, green under the first value in zones, red above the last and a shade from green to red. |
| [`sort_scores_truth`](#oplot.outlier_scores.sort_scores_truth)(scores, truth)                 | Sort the aligned scores and truth arrays from lowest to largest                                                                                                           |

### oplot.outlier_scores.find_last_normal_idx(sorted_truth)

Return the index of the last 0 in the sorted_truth array

* **Parameters:**
  **sorted_truth** – an array of 0 or 1
* **Returns:**
  an int, the last idx of a 0 in sorted_truth, or -1 if there is none

```pycon
>>> find_last_normal_idx(np.array([0, 1, 0, 1, 1]))
2
>>> find_last_normal_idx(np.array([1, 1]))
-1
```

### oplot.outlier_scores.find_prop_markers(sorted_scores, sorted_truth, ratio_markers=(1, 0.75, 0.5), add_full_out_zone=True)

Find the score thresholds starting at which the proportion of n_normal / n_total
is below the values in ratio_markers. If the proportion is never reached, the
proportions are skipped and the thresholds array is shorter than the ratio_markers tuple.
If add_full_out_zone is set to True, the zone where all scores are from abnormal sound is added and
any zone above that one is removed.

The proportion is measured at a score, counting every sample with that score or a
lower one, so tied scores give the same thresholds whatever their order. A
proportion that falls below several markers at once gives that score once per
marker, so thresholds line up with ratio_markers (with `add_full_out_zone`, the
last threshold may repeat one of them). Scores must be sorted and free of NaN.

```pycon
>>> scores = [1, 2, 3, 4]
>>> find_prop_markers(scores, [0, 0, 1, 1], ratio_markers=(1, 0.75, 0.5), add_full_out_zone=False)
array([3, 3])
>>> find_prop_markers(scores, [0, 0, 1, 1], ratio_markers=(1, 0.75, 0.5))
array([2])
```

Ties: the order of equally scored samples does not matter.

```pycon
>>> a = find_prop_markers([1, 2, 2, 3], [0, 0, 1, 1], ratio_markers=(1, 0.7))
>>> b = find_prop_markers([1, 2, 2, 3], [0, 1, 0, 1], ratio_markers=(1, 0.7))
>>> bool((a == b).all())
True
```

### oplot.outlier_scores.get_confused_part(sorted_scores, sorted_truth)

Return the scores in the confused zone, i.e. scores whose range of values contains normal and anormal samples.

* **Parameters:**
  * **sorted_scores** – an array of outlier scores, higher is more abnormal
  * **sorted_truth** – an array of 0 for normal and 1 for abnormal
* **Returns:**
  an array of scores

### oplot.outlier_scores.get_confusion_zones_percentiles(scores, truth, n_percentiles=1)

Get the boundaries of percentile zones inside the confused zone, i.e. the scores
between the lowest anomaly score and the highest normal score.

When the classes do not overlap, the gap `(max_normal, min_anomaly)` is returned
(as a tuple, like the `n_percentiles == 1` case; otherwise an array).
Otherwise the percentiles are those of whichever class (normal or anomaly) has
more samples in the confused zone (a tie in the counts uses the anomaly scores), and the zone’s two ends are
always included.

* **Parameters:**
  * **scores** – an array of outlier scores
  * **truth** – an array of 0 for normal and 1 for abnormal
  * **n_percentiles** – the number of percentiles required
* **Returns:**
  an array of scores marking the boundary of the percentile zones

### oplot.outlier_scores.get_confusion_zones_std(scores, truth=None, n_zones=6, std_per_zone=0.5)

Get a list of zones boundaries based on the standard deviation of the normal scores

The first boundary is the mean of the normal scores, then one every
`std_per_zone` standard deviations above it. That is intended: [`plot_scores_and_zones()`](#oplot.outlier_scores.plot_scores_and_zones) paints scores at or below `zones[0]`
green, so the green region is the lower, more clearly normal half of the normal
scores, and the shade shifts to red as scores climb above the mean.

* **Parameters:**
  * **scores** – an array of outlier scores
  * **truth** – an array of 0 for normal and 1 for abnormal
  * **n_zones** – the number of zones required
  * **std_per_zone** – the number of standard deviation per zone
* **Returns:**
  an array of scores marking the boundary of the percentile zones

### oplot.outlier_scores.get_percentiles(scores, n_percentiles)

A function computing the n_percentiles of scores. If n_percentiles is larger than
len(scores), the scores are interpolated.

```pycon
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
```

A single score has nothing to interpolate: it is repeated.

```pycon
>>> get_percentiles([5], n_percentiles=3)
array([5, 5, 5])
```

### oplot.outlier_scores.plot_scores_and_zones(scores, zones, box=None, title=None, lines=True)

Plot the scores on a timeline with color according to which zone they belong too, green under the first
value in zones, red above the last and a shade from green to red.

* **Parameters:**
  * **scores** – an array of scores
  * **zones** – the limit of the zones
  * **box** – limits to display the plot
  * **title** – name of the plot
  * **lines** – whether to show lines at the limit of the zones
* **Returns:**

### oplot.outlier_scores.sort_scores_truth(scores, truth)

Sort the aligned scores and truth arrays from lowest to largest
