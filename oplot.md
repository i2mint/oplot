> built 2026-12-23 18:02 UTC from 3f616d8 (master) · oplot 0.1.31. Details: build_info.json

# index.html.md

`oplot` is a medley of various plotting and visualization functions, with
`matplotlib` and `seaborn` in the background.

# matrix.py

```python
import pandas as pd
from oplot import heatmap

d = pd.DataFrame(
    [
        {"A": 1, "B": 3, "C": 1},
        {"A": 1, "B": 3, "C": 2},
        {"A": 5, "B": 5, "C": 4},
        {"A": 3, "B": 2, "C": 2},
        {"A": 1, "B": 3, "C": 3},
        {"A": 4, "B": 3, "C": 1},
        {"A": 5, "B": 1, "C": 3},
    ]
)
heatmap(d)
```

![image](https://user-images.githubusercontent.com/1906276/127305086-94c54108-4ff2-471d-b808-89e0ae0f51d9.png)

Lot’s more control is available. Signature is

```python
(X, y=None, col_labels=None, figsize=None, cmap=None, return_gcf=False, 
ax=None, xlabel_top=True, ylabel_left=True, xlabel_bottom=True, 
ylabel_right=True, **kwargs)

```

# multiplots.py

The multiplots module contains functions to make “grid like” plot made of
several different plots. The main parameter is an iterator of functions, each
taking an ax as input and drawing something on it.

For example:

![](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-06_at_06.23.21.png) oplot import ax_func_to_plot

```python
# ax_func just takes a matplotlib axix and draws something on it
def ax_func(ax):
    ax.plot([1, 5, 3])


# with an iterable of functions like ax_func, ax_func_to_plot makes
# a simple grid plot. The parameter n_per_row control the number of plots
# per row
ax_func_to_plot(
    [ax_func] * 6,
    n_per_row=3,
    width=5,
    height_row=3,
    x_labels="x axis name",
    y_labels="y axis name",
    outer_axis_labels_only=True,
)
```

![image](https://user-images.githubusercontent.com/1906276/127305797-948851fa-6cb0-4d19-aac1-6508ee7db04f.png)

In some cases, the number of plots on the grid may be large enough to exceed
the memory limit available to be saved on a single plot. In that case the function
multiplot_with_max_size comes handy. You can specify a parameter
max_plot_per_file, and if needed several plots with no more than that many
plots will be created.

# ui_scores_mapping.py

The module contains functions to make “sigmoid like” mappings. The original
and main intent is to provide function to map outlier scores to a bounded range,
typically (0, 10). The function look like a sigmoid but in reality is linear
over a predefined range, allowing for little “distortion” over a range of
particular interest.

```python
from oplot import make_ui_score_mapping
import numpy as np

# the map will be linear in the range 0 to 5. By default the range
# of the sigmoid will be (0, 10)
sigmoid_map = make_ui_score_mapping(min_lin_score=0, max_lin_score=5)

x = np.arange(-10, 15)
y = [sigmoid_map(i) for i in x]

plt.plot(x, y)
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/ScreenShot2021-01-06at07.21.26.png)

# outlier_scores.py

This module contains functions to plot outlier scores with colors corresponding
to chosen thresholds.

```python
from oplot import plot_scores_and_zones

scores = np.random.random(200)
plot_scores_and_zones(scores, zones=[0, 0.25, 0.5, 0.9])
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-06_at_08.32.16.png)

find_prop_markers, get_confusion_zone_percentiles and get_confusion_zones_std provides tools
to find statistically meaningfull zones.

# plot_audio.py

Here two functions of interest, plot_spectra which does what the name implies,
and plot_wf_and_spectro which gives two plots on top of each others:

a) the samples of wf over time

b) the aligned spectra

Parameters allows to add vertical markers to the plot like in the example below.

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-06_at_09.08.55.png)

# plot_data_set.py

## density_distribution

Plots the density distribution of different data sets (arrays).

Example of a data dict with data having two different distributions:

```python
data_dict = {
    "Unicorn Heights": np.random.normal(loc=6, scale=1, size=1000),
    "Dragon Wingspan": np.concatenate(
        [
            np.random.normal(loc=3, scale=0.5, size=500),
            np.random.normal(loc=7, scale=0.5, size=500),
        ]
    ),
}
```

Plot this with all the defaults:

```python
density_distribution(data_dict)
```

![image](https://github.com/user-attachments/assets/8062469d-564e-40f4-9b94-9db1f4ab1e04)

Plot this with a bunch of configurations:

```python
from matplotlib import pyplot as plt

# Plot with customized arguments
fig, ax = plt.subplots(figsize=(10, 6))
density_distribution(
    data_dict,
    ax=ax,
    axvline_kwargs={
        "Unicorn Heights": {"color": "magenta", "linestyle": ":"},
        "Dragon Wingspan": {"color": "cyan", "linestyle": "-."},
    },
    line_width=2,
    location_linestyle="-.",
    colors=("magenta", "cyan"),
    density_plot_func=sns.histplot,
    density_plot_kwargs={"fill": True},
    text_kwargs={"x": 0.1, "y": 0.9, "bbox": dict(facecolor="yellow", alpha=0.5)},
    mean_line_kwargs={"linewidth": 2},
)
ax.set_title("Customized Density Plot")
plt.show()
```

![image](https://github.com/user-attachments/assets/a105d82e-7c35-41ea-a9a4-b276ed845ca9)

## scatter_and_color_according_to_y

Next, we have a look at `scatter_and_color_according_to_y`, which makes a 2d
or 3d scatter plot with color representing the class. The dimension reduction
is controled by the paramters projection and dim_reduct.

from oplot.plot_data_set import scatter_and_color_according_to_y
from sklearn.datasets import make_classification

```python
from oplot import scatter_and_color_according_to_y

X, y = make_classification(
    n_samples=500, n_features=20, n_classes=4, n_clusters_per_class=1
)

scatter_and_color_according_to_y(X, y, projection="2d", dim_reduct="PCA")
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-06_at_11.36.02.png)
```python
from oplot import scatter_and_color_according_to_y

scatter_and_color_according_to_y(X, y, projection="3d", dim_reduct="LDA")
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-06_at_11.36.07.png)

There is also that little one, which I don’t remeber ever using and needs some work:

```python
from oplot import side_by_side_bar

side_by_side_bar([[1, 2, 3], [4, 5, 6]], list_names=["you", "me"])
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-06_at_11.56.42.png)

## plot_stats.py

This module contains functions to plot statistics about datasets or model
results.
The confusion matrix is a classic easy one, below is a modification of an
sklearn function:

```python
from oplot.plot_stats import plot_confusion_matrix
from sklearn.datasets import make_classification

X, truth = make_classification(
    n_samples=500, n_features=20, n_classes=4, n_clusters_per_class=1
)

# making a copy of truth and messing with it
y = truth.copy()
y[:50] = (y[:50] + 1) % 4

plot_confusion_matrix(y, truth)
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-06_at_12.59.52.png)

`make_normal_outlier_timeline` plots the scores with a color/legend given by
the aligned list truth

```python
from oplot.plot_stats import make_normal_outlier_timeline

scores = np.arange(-1, 3, 0.1)
tags = np.array(
    ["normal"] * 20 + ["outlier"] * 15 + ["crazy"] * (len(scores) - 20 - 15)
)
make_normal_outlier_timeline(tags, scores)
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-07_at_05.46.39.png)

`make_tables_tn_fp_fn_tp` is convenient to obtain True Positive and False Negative
tables. The range of thresholds is induced from the data.

```python
from oplot.plot_stats import make_tables_tn_fp_fn_tp

scores = np.arange(-1, 3, 0.1)
truth = scores > 2.5
make_tables_tn_fp_fn_tp(truth, scores)
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-07_at_05.51.23.png)

`render_mpl_table` takes any pandas dataframe and turn it into a pretty plot
which can then be saved as a pdf for example.

```python
from oplot.plot_stats import make_tables_tn_fp_fn_tp, render_mpl_table

scores = np.arange(-1, 3, 0.1)
truth = scores > 2.5
df = make_tables_tn_fp_fn_tp(truth, scores)
render_mpl_table(df)
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-07_at_05.54.23.png)

`plot_outlier_metric_curve` plots ROC type. You specify which pair of statistics
you want to display along with a list of scores and truth (0 for negative, 1 for positive).
The chance line is computed and displayed by default and the total area is returned.

```python
from oplot.plot_stats import plot_outlier_metric_curve

# list of scores with higher average scores for positive events
scores = np.concatenate([np.random.random(100), np.random.random(100) * 2])
truth = np.array([0] * 100 + [1] * 100)

pair_metrics = {"x": "recall", "y": "precision"}
plot_outlier_metric_curve(truth, scores, pair_metrics=pair_metrics)
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-07_at_06.04.52.png)

There are many choices for the statistics to display, some pairs making more or
less sense, some not at all.

```python
from oplot.plot_stats import plot_outlier_metric_curve

pair_metrics = {"x": "false_positive_rate", "y": "false_negative_rate"}
plot_outlier_metric_curve(truth, scores, pair_metrics=pair_metrics)
```

![image](https://raw.githubusercontent.com/i2mint/oplot/master/readme_plots/Screen_Shot_2021-01-07_at_06.11.13.png)

The full list of usable statistics along with synonymous:

```python
# all these scores except for MCC gives a score between 0 and 1.
# I normalized MMC into what I call NNMC in order to keep the same scale for all.
base_statistics_dict = {
    "TPR": lambda tn, fp, fn, tp: tp / (tp + fn),
    # sensitivity, recall, hit rate, or true positive rate
    "TNR": lambda tn, fp, fn, tp: (
        tn / (tn + fp)
    ),  # specificity, selectivity or true negative rate
    "PPV": lambda tn, fp, fn, tp: (
        tp / (tp + fp)
    ),  # precision or positive predictive value
    "NPV": lambda tn, fp, fn, tp: tn / (tn + fn),  # negative predictive value
    "FNR": lambda tn, fp, fn, tp: fn / (fn + tp),  # miss rate or false negative rate
    "FPR": lambda tn, fp, fn, tp: fp / (fp + tn),  # fall-out or false positive rate
    "FDR": lambda tn, fp, fn, tp: fp / (fp + tp),  # false discovery rate
    "FOR": lambda tn, fp, fn, tp: fn / (fn + tn),  # false omission rate
    "TS": lambda tn, fp, fn, tp: tp / (tp + fn + fp),
    # threat score (TS) or Critical Success Index (CSI)
    "ACC": lambda tn, fp, fn, tp: (tp + tn) / (tp + tn + fp + fn),  # accuracy
    "F1": lambda tn, fp, fn, tp: (2 * tp) / (2 * tp + fp + fn),  # F1 score
    "NMCC": lambda tn, fp, fn, tp: (
        (
            (tp * tn - fp * fn) / ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
            + 1
        )
        / 2
    ),
    # NORMALIZED TO BE BETWEEN 0 AND 1 Matthews correlation coefficient
    "BM": lambda tn, fp, fn, tp: tp / (tp + fn) + tn / (tn + fp) - 1,
    # Informedness or Bookmaker Informedness
    "MK": lambda tn, fp, fn, tp: tp / (tp + fp) + tn / (tn + fn) - 1,
}  # Markedness

synonyms = {
    "TPR": ["recall", "sensitivity", "true_positive_rate", "hit_rate", "tpr"],
    "TNR": ["specificity", "SPC", "true_negative_rate", "selectivity", "tnr"],
    "PPV": ["precision", "positive_predictive_value", "ppv"],
    "NPV": ["negative_predictive_value", "npv"],
    "FNR": ["miss_rate", "false_negative_rate", "fnr"],
    "FPR": ["fall_out", "false_positive_rate", "fpr"],
    "FDR": ["false_discovery_rate", "fdr"],
    "FOR": ["false_omission_rate", "for"],
    "TS": ["threat_score", "critical_success_index", "CSI", "csi", "ts"],
    "ACC": ["accuracy", "acc"],
    "F1": ["f1_score", "f1", "F1_score"],
    "NMCC": ["normalized_Matthews_correlation_coefficient", "nmcc"],
    "BM": ["informedness", "bookmaker_informedness", "bi", "BI", "bm"],
    "MK": ["markedness", "mk"],
}
```

# Ploting Distributions/Density

Testing the kdeplot_w_boundary_condition Function

This section provides sample code to test the kdeplot_w_boundary_condition function with data drawn from two Gaussian distributions, using a boundary condition lambda X, Y: Y <= X.

## Generate some data to test on

```python
import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Parameters for the first Gaussian blob
mean1 = [0, 0]
cov1 = [[1, 0.5], [0.5, 1]]  # Positive correlation

# Parameters for the second Gaussian blob
mean2 = [4, 4]
cov2 = [[1, -0.3], [-0.3, 1]]  # Slight negative correlation

# Number of samples per blob
n_samples = 500

# Generate samples for the first blob
x1, y1 = np.random.multivariate_normal(mean1, cov1, n_samples).T

# Generate samples for the second blob
x2, y2 = np.random.multivariate_normal(mean2, cov2, n_samples).T

# Combine the data
x = np.concatenate([x1, x2])
y = np.concatenate([y1, y2])

# Create a DataFrame
data = pd.DataFrame({"x": x, "y": y})
```

## Plot with Boundary Condition `y ≤ x`

```python
from oplot import kdeplot_w_boundary_condition
import matplotlib.pyplot as plt

# Define the boundary condition function
boundary_condition = lambda X, Y: Y <= X

# Plot using the custom KDE function
ax = kdeplot_w_boundary_condition(
    data=data,
    x="x",
    y="y",
    boundary_condition=boundary_condition,
    fill=True,
    cmap="viridis",
    figsize=(8, 6),
    levels=15,  # Increased levels for better resolution
)

# Add a title
ax.set_title("KDE Plot with Boundary Condition: y ≤ x")

# Show the plot
plt.show()
```

![image](https://github.com/user-attachments/assets/4c67d06f-0907-4a9e-9b95-2f12870a205e)

## Plot Without Boundary Condition

```python
ax = kdeplot_w_boundary_condition(
    data=data,
    x="x",
    y="y",
    boundary_condition=None,  # No boundary condition
    fill=True,
    cmap="viridis",
    figsize=(8, 6),
    levels=15,
)

# Add a title
ax.set_title("KDE Plot without Boundary Condition")

# Show the plot
plt.show()
```

![image](https://github.com/user-attachments/assets/8ea779cf-7dc0-4aae-a3e1-194abf2046bd)

### Output

When you run the code above, you will get two plots:
1.	With Boundary Condition: The KDE plot will display density only in regions where `y ≤ x`, effectively masking out areas where `y > x`.
2.	Without Boundary Condition: The KDE plot will display the density over the entire range of the data, showing both Gaussian blobs fully.

Additional Tests with Different Boundary Conditions

## Boundary Condition `y ≥ x`

```python
# Define a different boundary condition function
boundary_condition = lambda X, Y: Y >= X

# Plot using the custom KDE function
ax = kdeplot_w_boundary_condition(
    data=data,
    x="x",
    y="y",
    boundary_condition=boundary_condition,
    fill=True,
    cmap="coolwarm",
    figsize=(8, 6),
    levels=15,
)

# Add a title
ax.set_title("KDE Plot with Boundary Condition: y ≥ x")

# Show the plot
plt.show()
```

![image](https://github.com/user-attachments/assets/32d06bc2-cd9f-4680-88ec-5dd3d9a79abd)

## Circular Boundary Condition

```python
# Define a circular boundary condition function
boundary_condition = lambda X, Y: (X - 2) ** 2 + (Y - 2) ** 2 <= 3**2

# Plot using the custom KDE function
ax = kdeplot_w_boundary_condition(
    data=data,
    x="x",
    y="y",
    boundary_condition=boundary_condition,
    fill=True,
    cmap="plasma",
    figsize=(8, 6),
    levels=15,
)

# Add a title
ax.set_title("KDE Plot with Circular Boundary Condition")

# Show the plot
plt.show()
```

![image](https://github.com/user-attachments/assets/e28fe762-98fe-4401-8c69-0863d176da78)


# api.html.md

# API reference

| [`oplot`](_autosummary/oplot.html.md#module-oplot)   | Plots that are frequently useful to us   |
|-----------------------------------------------------------------------|------------------------------------------|


# _autosummary/oplot.html.md

# oplot

Plots that are frequently useful to us

### Modules

| [`distributions`](_autosummary/oplot.distributions.html.md#module-oplot.distributions)         | Plot distributions (density etc.) of data.                                                                      |
|---------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| [`matrix`](_autosummary/oplot.matrix.html.md#module-oplot.matrix)                       | Plotting matrices and matrix-structured data                                                                    |
| [`multi_plot`](_autosummary/oplot.multi_plot.html.md#module-oplot.multi_plot)               | Plotting multiple datas in a same figure                                                                        |
| [`multiplots`](_autosummary/oplot.multiplots.html.md#module-oplot.multiplots)               | Drawing multiple plots in a single figure                                                                       |
| [`my`](_autosummary/oplot.my.html.md#module-oplot.my)                               | What matplotlib has already -- but with the interface I'd like                                                  |
| [`outlier_scores`](_autosummary/oplot.outlier_scores.html.md#module-oplot.outlier_scores)       | Visualizing various regions in a list of scores.                                                                |
| [`plot_audio`](_autosummary/oplot.plot_audio.html.md#module-oplot.plot_audio)               | Functions intended to plot waveform and spectra plus some timestamps information as vertical lines on the plots |
| [`plot_data_set`](_autosummary/oplot.plot_data_set.html.md#module-oplot.plot_data_set)         | Function to reduce and plot data in 2 or 3 dimensions                                                           |
| [`plot_mappings`](_autosummary/oplot.plot_mappings.html.md#module-oplot.plot_mappings)         | Plot mappings (e.g. dicts, Series, etc.).                                                                       |
| [`plot_stats`](_autosummary/oplot.plot_stats.html.md#module-oplot.plot_stats)               | Functions to represent the accuracy of outlier or classification algorithms                                     |
| [`sequences`](_autosummary/oplot.sequences.html.md#module-oplot.sequences)                 | Plotting sequences                                                                                              |
| [`ui_scores_mapping`](_autosummary/oplot.ui_scores_mapping.html.md#module-oplot.ui_scores_mapping) | Functions to create and plot outlier scores (or other) in a fixed bounded range.                                |
| [`util`](_autosummary/oplot.util.html.md#module-oplot.util)                           | Utils                                                                                                           |


# _autosummary/oplot.distributions.html.md

# oplot.distributions

Plot distributions (density etc.) of data.

### Functions

| [`kdeplot_w_boundary_condition`](_autosummary/oplot.distributions.html.md#oplot.distributions.kdeplot_w_boundary_condition)([data, x, y, ...])   | Custom KDE plot that respects a boundary condition and handles datetime data.   |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|

### oplot.distributions.kdeplot_w_boundary_condition(data=None, `*`, x=None, y=None, boundary_condition=None, ax=None, levels=10, fill=True, cmap=None, figsize=None, \*\*kwargs)

Custom KDE plot that respects a boundary condition and handles datetime data.

This is useful because sometimes when you have data that fits certain conditions
(e.g. y <= x), you want to plot the KDE of the data but only where the condition
is met. If you scatter the data, you can see the boundary, but the KDE plot will
not respect the boundary. This function allows you to specify a boundary condition
and only plot the KDE where the condition is met.

### Parameters

- data: DataFrame, optional
  : Dataset for plotting.
- x, y: vectors or keys in `data`
  : Variables that specify positions on the x and y axes.
- boundary_condition: function
  : Function that takes arrays of x and y values and returns a boolean array
    indicating where the density should be zero.
- ax: matplotlib Axes, optional
  : Axes object to draw the plot onto; otherwise, uses the current Axes.
- \*\*kwargs: dict
  : Additional keyword arguments passed to matplotlib contour functions.

### Returns

- ax: matplotlib Axes
  : The Axes object with the plot drawn onto it.

### Examples

```pycon
>>> import numpy as np
>>> import pandas as pd
>>> import matplotlib.pyplot as plt
```

Generate sample data

```pycon
>>> np.random.seed(42)
>>> x = np.random.normal(0, 1, 500)
>>> y = np.random.normal(0, 1, 500)
>>> data = pd.DataFrame({'x': x, 'y': y})
```

Define a boundary condition

```pycon
>>> boundary_condition = lambda X, Y: Y <= X
```

Plot using the custom KDE function

```pycon
>>> ax = kdeplot_w_boundary_condition(
...     data=data,
...     x='x',
...     y='y',
...     boundary_condition=boundary_condition,
...     fill=True,
...     cmap='viridis',
...     levels=15
... )
```


# _autosummary/oplot.matrix.html.md

# oplot.matrix

Plotting matrices and matrix-structured data

### Functions

| [`get_figsize_to_fit`](_autosummary/oplot.matrix.html.md#oplot.matrix.get_figsize_to_fit)(shape[, max_size])            | Calculate a proportional figsize based on the dimensions of the dataframe, with the larger dimension capped at `max_size`.                                                                                                                              |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`heatmap`](_autosummary/oplot.matrix.html.md#oplot.matrix.heatmap)(X[, y, col_labels, figsize, cmap, ...])  | Heatmap plot of (X, y) sklearn-like data                                                                                                                                                                                                                |
| [`heatmap_sns`](_autosummary/oplot.matrix.html.md#oplot.matrix.heatmap_sns)(df, \*[, cmap, xlabel, ylabel, ...]) | A reusable heatmap function to visualize numerical dataframes with customizable options, including adding vertical and horizontal lines for better readability.                                                                                         |
| [`hierarchical_cluster_sorted_heatmap`](_autosummary/oplot.matrix.html.md#oplot.matrix.hierarchical_cluster_sorted_heatmap)(df[, ...])   | A function to plot a square df (i.e. same indices and columns) that contains distances/similarities as it's values, as a heatmap whose indices and columns are sorted according to a hierarchical clustering (based on the distances listed in the df). |
| `labeled_heatmap`(X[, y, col_labels])                                                             |                                                                                                                                                                                                                                                         |
| [`plot_simil_mat_with_labels`](_autosummary/oplot.matrix.html.md#oplot.matrix.plot_simil_mat_with_labels)(simil_mat, y[, ...])  | A function that plots similarity matrices, grouping labels together and sorting by descending sum of similarities within a group.                                                                                                                       |
| `vlines_of_matrix`(X[, y, col_labels, ...])                                                       |                                                                                                                                                                                                                                                         |
| [`vlines_ranges`](_autosummary/oplot.matrix.html.md#oplot.matrix.vlines_ranges)(X[, aggr, axis])                   | vlines plot statistics of X matrix data                                                                                                                                                                                                                 |
| [`xy_boxplot`](_autosummary/oplot.matrix.html.md#oplot.matrix.xy_boxplot)(X[, y, col_labels, grid_size])        | Boxplot of X (sklearn-like) data, grouped by y (if given)                                                                                                                                                                                               |

### oplot.matrix.get_figsize_to_fit(shape, max_size=11)

Calculate a proportional figsize based on the dimensions of the dataframe, with the larger dimension
capped at `max_size`.

### Parameters

- shape: shape of the matrix (rows, cols).
- max_size: The maximum size for the larger dimension (default 9).

### Returns

- A tuple representing the figsize (width, height).

### oplot.matrix.heatmap(X, y=None, col_labels=None, figsize=None, cmap=None, return_gcf=False, ax=None, xlabel_top=True, ylabel_left=True, xlabel_bottom=True, ylabel_right=True, \*\*kwargs)

Heatmap plot of (X, y) sklearn-like data

The rows and columns of a `DataFrame` are labeled with its index and its columns,
unless `y` or `col_labels` are given (`col_labels=False` for no column labels).
When there are too many to be read, only every n-th is written. The room there is, is
that of the axes at the time of the call: lay the figure out before, not after.
An `extent` gives the axes other coordinates, so these labels are left out then.
Labels are on both sides; `ylabel_right=False` keeps them off a plot to the right.

Draws on `ax` if given. If not, draws on a new figure of size `figsize`, or on
the current one if `figsize` is `False`.

```pycon
>>> _, ax = plt.subplots()
>>> heatmap(pd.DataFrame({"A": [1, 2], "B": [3, 4]}, index=["x", "y"]), ax=ax)
>>> [tick.label1.get_text() for tick in ax.xaxis.get_major_ticks()]
['A', 'B']
>>> [tick.label1.get_text() for tick in ax.yaxis.get_major_ticks()]
['x', 'y']
>>> plt.close()
```

### oplot.matrix.heatmap_sns(df, `*`, cmap='Oranges', xlabel=None, ylabel=None, xlabel_fontsize=12, ylabel_fontsize=12, x_tick_fontsize=10, y_tick_fontsize=10, figsize=11, x_tick_rotation=90, y_tick_rotation=0, show_colorbar=False, vert_lines=5, horiz_lines=5, linewidths=0.5, linecolor='white', major_line_color='#D3D3D3', major_line_style='-', vmin=0.2, vmax=1)

A reusable heatmap function to visualize numerical dataframes with customizable options, including adding
vertical and horizontal lines for better readability.

### Parameters

- df: The dataframe to plot.
- cmap: The color map to use (default “Oranges”).
- xlabel: Optional label for the x-axis.
- ylabel: Optional label for the y-axis.
- xlabel_fontsize: Font size for x-axis label (default 12).
- ylabel_fontsize: Font size for y-axis label (default 12).
- tick_fontsize: Font size for tick labels (default 10).
- figsize: Dimensions of the figure (if a tuple) or max dimension size if int (default is 9)
- rotation: Rotation angle for x-tick labels (default 90).
- show_colorbar: Whether to display the colorbar (default False).
- vert_lines: Vertical lines either as an int (step), a list of positions, or None (default 5).
- horiz_lines: Horizontal lines either as an int (step), a list of positions, or None (default 5).
- linewidths: Line width between cells (default 0.5).
- linecolor: Color of the grid lines (default “white”).
- major_line_color: Color of major grid lines (default “#D3D3D3”).
- major_line_style: Style of major grid lines (default “-“).
- vmin: Minimum color value for heatmap (default 0.2 for better contrast).
- vmax: Maximum color value for heatmap (default 1 for better contrast).

```pycon
>>> import numpy as np
>>> import pandas as pd
>>> df = pd.DataFrame(np.random.rand(20, 10), columns=list('ABCDEFGHIJ'))
```

Using default vertical and horizontal lines every 5 rows and columns

```pycon
>>> heatmap_sns(df)
```

Customizing the intervals for vertical and horizontal lines

```pycon
>>> heatmap_sns(df, vert_lines=3, horiz_lines=[4, 8, 12])
```

Specifying exact positions for vertical and horizontal lines

```pycon
>>> heatmap_sns(df, vert_lines=[2, 5, 8], horiz_lines=[1, 6, 11], cmap="Blues", show_colorbar=True)
```

### oplot.matrix.hierarchical_cluster_sorted_heatmap(df, only_return_sorted_df=False, seaborn_heatmap_kwargs=None)

A function to plot a square df (i.e. same indices and columns) that contains distances/similarities as it’s values,
as a heatmap whose indices and columns are sorted according to a hierarchical clustering
(based on the distances listed in the df).

* **Parameters:**
  * **df** – The distance (or similarity) square matrix
  * **only_return_sorted_df** – Default False. Set to True to return the df instead of the heatmap
  * **seaborn_heatmap_kwargs** – the arguments to use in seaborn.heatmap (default is dict(cbar=False))
* **Returns:**
  whatever sns.heatmap returns, or the sorted df if only_return_sorted_df=True

### oplot.matrix.plot_simil_mat_with_labels(simil_mat, y, inner_class_ordering='mean_shift_clusters', brightness=1.0, figsize=(10, 10))

A function that plots similarity matrices, grouping labels together and sorting by descending sum of similarities
within a group.

### oplot.matrix.vlines_ranges(X, aggr=('min', 'median', 'max'), axis=0, \*\*kwargs)

vlines plot statistics of X matrix data

### oplot.matrix.xy_boxplot(X, y=None, col_labels=None, grid_size=None)

Boxplot of X (sklearn-like) data, grouped by y (if given)


# _autosummary/oplot.multi_plot.html.md

# oplot.multi_plot

Plotting multiple datas in a same figure

### Functions

| [`ax_func_to_plot`](_autosummary/oplot.multi_plot.html.md#oplot.multi_plot.ax_func_to_plot)(list_func_per_ax[, ...])    | Each function in list_func_per_ax takes an ax as input and draw something on it   |
|----------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`multi_row_plot`](_autosummary/oplot.multi_plot.html.md#oplot.multi_plot.multi_row_plot)([data_list, plot_func, ...]) | Quickly plotting multiple rows of data.                                           |

### oplot.multi_plot.ax_func_to_plot(list_func_per_ax, n_per_row=3, title=None, title_font_size=10, width=15, height_row=10, saving_path=None, rec_padding=(0, 0, 0, 0), x_labels=None, y_labels=None, outer_axis_labels_only=False, show=True)

Each function in list_func_per_ax takes an ax as input and draw something on it

outer_axis_labels_only: if set to true, only the axis labels on the left column and bottom row will show
x_labels: the label on all x-axis
y_labels: the label on all the y-axis

### oplot.multi_plot.multi_row_plot(data_list=(), plot_func=<function plot>, figsize=3, plot_func_kwargs=None, ax_calls=())

Quickly plotting multiple rows of data.

* **Parameters:**
  * **data_list** – 

    The list of datas to plot. For each “row_data” of data_list, a row will be created and plot_func
    will be called, using that item as input. If row_data is:
    > * a dict, plot_func(\*\*dict(plot_func_kwargs, \*\*row_data)) will be called to populate that row
    > * a tuple, plot_func(\*row_data, \*\*plot_func_kwargs) will be called to populate that row
    > * if not, plot_func(row_data, \*\*plot_func_kwargs) will be called to populate that row
  * **plot_func** – The plotting function to use.
  * **figsize** – 

    The figsize to use. If
    * a tuple of length 2, figure(figsize=figsize) will be called to create the figure
    * a number (int or float), figure(figsize=(16, n_rows \* figsize_units_per_row)) will be called
    * If None, figure won’t be called (we assume therefore, it’s been created already, for example
  * **plot_func_kwargs** – The kwargs to use as arguments of plot_func for every data row.
  * **ax_calls** – 

    A list of (attr, args, kwargs) triples that will result in calling
    : getattr(ax, attr)(\*args, \*\*kwargs)

    for every ax in ax_list (the list of row axes)
* **Returns:**
  ax_list, the list of axes for each row


# _autosummary/oplot.multiplots.html.md

# oplot.multiplots

Drawing multiple plots in a single figure

### Functions

| [`ax_func_to_plot`](_autosummary/oplot.multiplots.html.md#oplot.multiplots.ax_func_to_plot)(list_func_per_ax[, ...])         | Draw one grid of plots from the individual plots                                                     |
|---------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| [`make_space_above`](_autosummary/oplot.multiplots.html.md#oplot.multiplots.make_space_above)(axes[, topmargin])              | increase figure size to make topmargin (in inches) space for titles, without changing the axes sizes |
| [`multiplot_with_max_size`](_autosummary/oplot.multiplots.html.md#oplot.multiplots.multiplot_with_max_size)(list_func_per_ax[, ...]) | Same as ax_func_to_plot but saves on several files                                                   |

### oplot.multiplots.ax_func_to_plot(list_func_per_ax, n_per_row=3, title=None, title_font_size=10, width=15, height_row=10, saving_path=None, x_labels=None, y_labels=None, outer_axis_labels_only=False, dpi=200, plot=True, h_pad=0, w_pad=0, title_offset=0)

Draw one grid of plots from the individual plots

* **Parameters:**
  * **list_func_per_ax** – a list/generator of functions, each taking an ax object as an input and plotting something on it
  * **n_per_row** – number of plots per row
  * **title** – global title of the plot
  * **title_font_size** – font size of the global title
  * **width** – width of the global plot
  * **height_row** – height of each row
  * **saving_path** – path where to save the plot, can be left to none in which case the plot is not saved
  * **x_labels** – label of the x axis
  * **y_labels** – label of the y axis
  * **outer_axis_labels_only** – if set to true, only the axis labels on the left column and bottom row will show
* **Returns:**

### oplot.multiplots.make_space_above(axes, topmargin=1)

increase figure size to make topmargin (in inches) space for
titles, without changing the axes sizes

### oplot.multiplots.multiplot_with_max_size(list_func_per_ax, max_plot_per_file=60, n_per_row=3, title=None, title_font_size=10, width=15, height_row=10, saving_path_format=None, x_labels=None, y_labels=None, outer_axis_labels_only=False, dpi=300, plot=True)

Same as ax_func_to_plot but saves on several files

* **Parameters:**
  **max_plot_per_file** – the maximum number of plots per file


# _autosummary/oplot.my.html.md

# oplot.my

What matplotlib has already – but with the interface I’d like

### Functions

| [`vlines`](_autosummary/oplot.my.html.md#oplot.my.vlines)(x[, ymin, ymax, marker, ...])   | `plt.vlines` that draws stems (`vlines(y)` plots y against its indices).   |
|-----------------------------------------------------------------------------------------|----------------------------------------------------------------------------|

### oplot.my.vlines(x, ymin=0, ymax=None, marker='o', marker_kwargs=None, colors='k', linestyles='solid', label='', data=None, \*\*kwargs)

`plt.vlines` that draws stems (`vlines(y)` plots y against its indices).

(The `hold` argument was removed: matplotlib dropped it long ago.)


# _autosummary/oplot.outlier_scores.html.md

# oplot.outlier_scores

Visualizing various regions in a list of scores. E.g. adding colored regions
corresponding to percentiles to a timeline of outlier scores

### Functions

| [`find_last_normal_idx`](_autosummary/oplot.outlier_scores.html.md#oplot.outlier_scores.find_last_normal_idx)(sorted_truth)               | Return the index of the last 0 in the sorted_truth array                                                                                                                  |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`find_prop_markers`](_autosummary/oplot.outlier_scores.html.md#oplot.outlier_scores.find_prop_markers)(sorted_scores, sorted_truth)   | Find the score thresholds starting at which the proportion of n_normal / n_total is below the values in ratio_markers.                                                    |
| [`get_confused_part`](_autosummary/oplot.outlier_scores.html.md#oplot.outlier_scores.get_confused_part)(sorted_scores, sorted_truth)   | Return the scores in the confused zone, i.e. scores whose range of values contains normal and anormal samples.                                                            |
| [`get_confusion_zones_percentiles`](_autosummary/oplot.outlier_scores.html.md#oplot.outlier_scores.get_confusion_zones_percentiles)(scores, truth)   | Get the boundaries of percentile zones inside the confused zone, i.e. the scores between the lowest anomaly score and the highest normal score.                           |
| [`get_confusion_zones_std`](_autosummary/oplot.outlier_scores.html.md#oplot.outlier_scores.get_confusion_zones_std)(scores[, truth, ...])    | Get a list of zones boundaries based on the standard deviation of the normal scores                                                                                       |
| [`get_percentiles`](_autosummary/oplot.outlier_scores.html.md#oplot.outlier_scores.get_percentiles)(scores, n_percentiles)           | A function computing the n_percentiles of scores.                                                                                                                         |
| [`plot_scores_and_zones`](_autosummary/oplot.outlier_scores.html.md#oplot.outlier_scores.plot_scores_and_zones)(scores, zones[, box, ...]) | Plot the scores on a timeline with color according to which zone they belong too, green under the first value in zones, red above the last and a shade from green to red. |
| [`sort_scores_truth`](_autosummary/oplot.outlier_scores.html.md#oplot.outlier_scores.sort_scores_truth)(scores, truth)                 | Sort the aligned scores and truth arrays from lowest to largest                                                                                                           |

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
`std_per_zone` standard deviations above it. That is intended: [`plot_scores_and_zones()`](_autosummary/oplot.outlier_scores.html.md#oplot.outlier_scores.plot_scores_and_zones) paints scores at or below `zones[0]`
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


# _autosummary/oplot.plot_audio.html.md

# oplot.plot_audio

Functions intended to plot waveform and spectra plus some timestamps information as vertical lines on the plots

### Functions

| [`plot_lines`](_autosummary/oplot.plot_audio.html.md#oplot.plot_audio.plot_lines)(ax, lines_loc[, label, color, ...])    | Function to draw vertical or horizontal lines on an ax   |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------|
| [`plot_spectro`](_autosummary/oplot.plot_audio.html.md#oplot.plot_audio.plot_spectro)(ax, wf[, chk_size, noverlap, sr])    |                                                          |
| [`plot_wf`](_autosummary/oplot.plot_audio.html.md#oplot.plot_audio.plot_wf)(ax, wf[, wf_line_width, wf_color])        |                                                          |
| [`plot_wf_and_spectro`](_autosummary/oplot.plot_audio.html.md#oplot.plot_audio.plot_wf_and_spectro)(wf[, figsize, chk_size, ...]) |                                                          |
| [`plot_wf_with_lines`](_autosummary/oplot.plot_audio.html.md#oplot.plot_audio.plot_wf_with_lines)(wf[, figsize, sr, ...])        |                                                          |

### oplot.plot_audio.plot_lines(ax, lines_loc, label=None, color='r', line_width=0.5, line_style='-', line_type='vert', alpha=1)

Function to draw vertical or horizontal lines on an ax

* **Parameters:**
  * **ax** – the matplolib axis on which to draw
  * **lines_loc** – the location of the lines
  * **labels** – a list of floats, the labels of the lines, optionsl
  * **colors** – a list of strings, the colors of the lines
  * **line_widths** – a list of floats, the widths of the lines
  * **def_col** – default color if no list of colors if provided
  * **line_type** – ‘vert’ or ‘horiz

### Examples

An initial plot

fig, ax = plt.subplots()
… ax.plot([1, 2, 3])

Adding vertical lines to the plot

plot_vlines(ax,
… lines_loc=[1,2],
… line_type=’horiz’,
… colors=[‘b’, ‘r’],
… line_widths=[0.5, 2],
… labels=[‘thin blue’, ‘wide red’])

### oplot.plot_audio.plot_spectro(ax, wf, chk_size=2048, noverlap=0, sr=44100)

* **Parameters:**
  * **ax**
  * **wf**
  * **chk_size**
  * **noverlap**
  * **sr**

### oplot.plot_audio.plot_wf(ax, wf, wf_line_width=0.8, wf_color='b')

* **Parameters:**
  * **ax**
  * **wf**
  * **wf_line_width**
  * **wf_color**

### oplot.plot_audio.plot_wf_and_spectro(wf, figsize=(40, 8), chk_size=2048, noverlap=0, sr=44100, spectra_ylim=None, wf_y_lim=None, wf_x_lim=None, spectra_xlim=None, n_sec_per_tick=None, vert_lines_samp=None, vert_lines_sec=None, vert_lines_colors=None, vert_lines_labels=None, vert_lines_width=None, vert_lines_style=None, alpha_lines=None, n_tick_dec=None, wf_line_width=1, wf_color='b', title=None, title_font_size=10)

* **Parameters:**
  * **wf**
  * **figsize**
  * **chk_size**
  * **noverlap**
  * **sr**
  * **spectra_ylim**
  * **wf_y_lim**
  * **wf_x_lim**
  * **spectra_xlim**
  * **n_sec_per_tick**
  * **vert_lines_samp**
  * **vert_lines_sec**
  * **vert_lines_colors**
  * **vert_lines_labels**
  * **vert_lines_width**
  * **vert_lines_style**
  * **alpha_lines**
  * **n_tick_dec**
  * **wf_line_width**
  * **wf_color**
  * **title**
  * **title_font_size**
* **Returns:**

### oplot.plot_audio.plot_wf_with_lines(wf, figsize=(40, 10), sr=44100, wf_y_lim=None, wf_x_lim=None, n_sec_per_tick=None, vert_lines_samp=None, vert_lines_sec=None, vert_lines_colors=None, vert_lines_labels=None, vert_lines_width=None, vert_lines_style=None, alpha_lines=None, n_tick_dec=None, wf_line_width=1, wf_color='b', title=None, title_font_size=10)

* **Parameters:**
  * **wf**
  * **figsize**
  * **sr**
  * **wf_y_lim**
  * **wf_x_lim**
  * **n_sec_per_tick**
  * **vert_lines_samp**
  * **vert_lines_sec**
  * **vert_lines_colors**
  * **vert_lines_labels**
  * **vert_lines_width**
  * **vert_lines_style**
  * **alpha_lines**
  * **n_tick_dec**
  * **wf_line_width**
  * **wf_color**
  * **title**
  * **title_font_size**
* **Returns:**


# _autosummary/oplot.plot_data_set.html.md

# oplot.plot_data_set

Function to reduce and plot data in 2 or 3 dimensions

Example of usage:

from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=300, n_features=4, centers=3, cluster_std=1.0)

y_conf = []
for i in range(len(y)):
…if y[i] == 0 or y[i] == 2:
…    y_conf.append(0)
…else:
…    y_conf.append(1)
y_conf = np.array(y_conf)

scatter_and_color_according_to_y(X, y_conf, col=’rainbow’, dim_reduct=’LDA’, projection=’3d’)

### Functions

| [`density_distribution`](_autosummary/oplot.plot_data_set.html.md#oplot.plot_data_set.density_distribution)(data_dict, \*[, ax, ...])   | Plots the density distribution of different data sets (arrays).                                   |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| `ensure_dict`(obj)                                                                                |                                                                                                   |
| [`ratio_comparison_vlines`](_autosummary/oplot.plot_data_set.html.md#oplot.plot_data_set.ratio_comparison_vlines)(y1, y2[, c1, c2])        | Plots vlines of y1/y2.                                                                            |
| [`save_figs_to_pdf`](_autosummary/oplot.plot_data_set.html.md#oplot.plot_data_set.save_figs_to_pdf)(figs[, pdf_filepath])           | Save figures to a single pdf                                                                      |
| [`scatter_and_color_according_to_y`](_autosummary/oplot.plot_data_set.html.md#oplot.plot_data_set.scatter_and_color_according_to_y)(X[, y, ...])    |                                                                                                   |
| [`side_by_side_bar`](_autosummary/oplot.plot_data_set.html.md#oplot.plot_data_set.side_by_side_bar)(list_of_values_for_bars[, ...]) | A plotting utility making side by side bar graphs from a list of list (of same length) of values. |

### oplot.plot_data_set.density_distribution(data_dict, \*, ax=None, axvline_kwargs=None, line_width=3, location_func=<function mean>, location_linestyle='--', display_location_text=True, colors=('blue', 'orange', 'green', 'red', 'purple', 'brown'), density_plot_func=<function kdeplot>, density_plot_kwargs=None, text_kwargs=(('x', 0.05), ('y', 0.05), ('bbox', {'alpha': 0.5, 'facecolor': 'white'})), mean_line_kwargs=None)

Plots the density distribution of different data sets (arrays).

* **Parameters:**
  * **data_dict** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `ndarray`]) – A dictionary where keys are labels and values are arrays to plot.
  * **ax** (`Axes` | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Matplotlib Axes object to plot on. If None, a new figure and axis will be created.
  * **axvline_kwargs** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A dictionary where keys are labels and values
    are dictionaries of axvline kwargs.
    If not provided, default colors and linestyle will be used.
  * **line_width** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Width of the density plot lines.
  * **display_means** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool) *,* *optional*) – Whether to display the means as text on the plot.
  * **means_linestyle** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *,* *optional*) – Linestyle for the mean vertical lines.
  * **colors** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)) – Tuple of colors to cycle through for the plots.
  * **density_plot_func** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – Function to use for density plotting.
  * **density_plot_kwargs** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Additional keyword arguments for density_plot_func.
  * **text_kwargs** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Additional keyword arguments for plt.text.
  * **mean_line_kwargs** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Additional keyword arguments for plt.axvline.

### Example

```pycon
>>> import numpy as np
>>> data_dict = {
...     'dist1': np.random.normal(0, 1, 100),
...     'dist2': np.random.normal(5, 2, 100)
... }
>>> density_distribution(data_dict)
>>> # This will plot the density distributions of dist1 and dist2 with vertical lines at their means.
```

```pycon
>>> fig, ax = plt.subplots()
>>> density_distribution(data_dict, ax=ax, display_location_text=False, colors=('red', 'blue'))
>>> # This will plot the density distributions on the provided axis.
```

### oplot.plot_data_set.ratio_comparison_vlines(y1, y2, c1='b', c2='k')

Plots vlines of y1/y2.

* **Parameters:**
  * **y1** – numerator
  * **y2** – denominator
  * **c1** – color of numerator
  * **c2** – color of denominator (will be a straight horizontal line placed at 1)
* **Returns:**
  what plt.plot returns

### oplot.plot_data_set.save_figs_to_pdf(figs, pdf_filepath=None)

Save figures to a single pdf

* **Parameters:**
  * **figs**
  * **pdf_filepath**
* **Returns:**

### oplot.plot_data_set.scatter_and_color_according_to_y(X, y=None, col='rainbow', projection='2d', dim_reduct='LDA', save=False, legend=True, saving_loc='/home/chris/', saving_name='myplot-', plot_tag_name=False, super_alpha=10, cmap_col='viridis', \*args, \*\*kwargs)

* **Parameters:**
  * **X** – an array of feature vectors
  * **y** – an array of tags
  * **col** – ‘random’ or ‘rainbow’. Rainbow tends to give more distinct colors
  * **projection** – ‘2d’ or ‘3d’
  * **dim_reduct** – ‘LDA’ or ‘PCA’, the dimension reduction method used (when needed)
    anything else and the function will use the first 2 or 3 coordinates by default
  * **iterated** – 

    whether or not to use iterated projection in LDA when the number of tags is 2
    : without the iterate projection, one would get only 1 dimension out of lda
      if set to False and the number of tags is 2 and the original space has dimension
      more than 2, the first two dimensions will be retained for the scatterplot
      (i.e. no smart drawing then). This last option can be useful when the iterated
      projection just yield points on a line.

    fall_back: when LDA cannot produce the required number of dimensions, PCA is used instead.
  * **save** – a boolean, whether or not the plot will be saved
  * **saving_loc** – a string, the location where the file will be saved. If none is given,
    it will be saved in the home folder
  * **args** – more argument for scatter
  * **kwargs** – more keyword argument for scatter
* **Returns:**
  a plot of 2d scatter plot of X with different colors for each tag

### oplot.plot_data_set.side_by_side_bar(list_of_values_for_bars, width=1, spacing=1, list_names=None, colors=None)

A plotting utility making side by side bar graphs from a list of list (of same length) of values.

* **Parameters:**
  * **list_of_values_for_bars** – list of list of values for the bar graphs
  * **width** – the width of the bar graphs
  * **spacing** – the size of the spacing between groups of bars
  * **list_names** – the names to assign to the bars, in the same order as in list_of_values_for_bars
  * **list_colors** – the colors to use for the bars, in the same order as in list_of_values_for_bars
* **Returns:**
  a nice plot!


# _autosummary/oplot.plot_mappings.html.md

# oplot.plot_mappings

Plot mappings (e.g. dicts, Series, etc.)

### Functions

| [`dict_bar_plot`](_autosummary/oplot.plot_mappings.html.md#oplot.plot_mappings.dict_bar_plot)(d[, title, figsize, ...])   | Plot a bar plot from a dictionary.   |
|--------------------------------------------------------------------------------------------|--------------------------------------|

### oplot.plot_mappings.dict_bar_plot(d, title='', figsize=(12, 5), `*`, numeric_x_axis=None, xlabel=None, ylabel=None, annotations=None, annotations_cutoff_length=None, annotations_font_size=None, annotations_font_size_width_factor=12, annotations_rotation=90)

Plot a bar plot from a dictionary.

Parameters

d
```rst
dict or pd.Series
```

: Dictionary or Series to plot.

title
```rst
str
```

: Title of the plot.

figsize
```rst
tuple
```

: Size of the plot.

numeric_x_axis
```rst
bool
```

: If True, x-axis is treated as numeric.

xlabel
```rst
str
```

: Label of the x-axis.

ylabel
```rst
str
```

: Label of the y-axis.

annotations
```rst
dict
```

: Dictionary of annotations to add to the plot.

annotations_cutoff_length
```rst
int
```

: Maximum length of annotations.

annotations_font_size
```rst
int
```

: Font size of annotations.

annotations_font_size_width_factor
```rst
float
```

: Factor to adjust font size based on bar width.

annotations_rotation
```rst
int
```

: Rotation of annotations.


# _autosummary/oplot.plot_stats.html.md

# oplot.plot_stats

Functions to represent the accuracy of outlier or classification algorithms

### Functions

| [`apply_function_on_consecutive`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.apply_function_on_consecutive)(scores, ...[, ...])   | Apply func to each block of consecutive value in scores if the corresponding values in arr_for_consec are constant                                                               |
|------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`area_under_points`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.area_under_points)(points)                           | Given a list of pair corresponding to the x and y coordinates of the points, find the area under the curve of the (simplest) piecewise linear function passing by all the points |
| [`cumulative_tn_fp_fn_tp`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.cumulative_tn_fp_fn_tp)(truth, scores)               | Compute efficiently the cumulative tn, fp, fn and tp                                                                                                                             |
| [`get_tn_fp_fn_tp`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.get_tn_fp_fn_tp)(truth, scores[, threshold])         | compute the counts of true negative, false positive, false negative and true positive as predicted by the outlier score for the given threshold                                  |
| [`list_mult`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.list_mult)(l, mult[, random_remainder])              | Extend the multiplication of lists by an integer naturally to float.                                                                                                             |
| [`make_heatmap`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.make_heatmap)(matrix_results, tags[, ...])           | Makes a heatmap plot of the matrix_results where the entries are rounded.                                                                                                        |
| [`make_normal_outlier_timeline`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.make_normal_outlier_timeline)(y, scores[, ...])      | Plots all scores grouped by their y values in order specified by y_order or np.unique(y) is left to None.                                                                        |
| [`make_tables_tn_fp_fn_tp`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.make_tables_tn_fp_fn_tp)(truth, scores[, ...])       | Make a table of counts of tn, fp, fn, tp for n_thresholds equally spaced in threshold_range                                                                                      |
| [`make_tn_fp_fn_tp_tag_lists`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.make_tn_fp_fn_tp_tag_lists)(truth, scores, ...)      | Return a dictionary with the keys being tp, tn, fp and fn and the corresponding values are the indices of the scores/truth/tags for the given threshold.                         |
| [`pair_metrics_to_reference`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.pair_metrics_to_reference)([pair_metrics, ...])      | Utility to compute the reference/chance curve for a pair metrics type curve.                                                                                                     |
| [`parallel_sort`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.parallel_sort)(iterable_list[, sort_idx])            | Sort several lists in iterable_list in parallel, according to the the list of index sort_idx                                                                                     |
| [`pick_equally_spaced_points`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.pick_equally_spaced_points)(values, n_points)        |                                                                                                                                                                                  |
| [`plot_confusion_matrix`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.plot_confusion_matrix)(y_true, y_pred[, fig, ...])   | This function prints and plots the confusion matrix.                                                                                                                             |
| [`plot_freqs_stats`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.plot_freqs_stats)(X[, upper_frequency, ...])         | X is intended to be the list/array of spectra, the function plots the mean, max and min of each frequency.                                                                       |
| [`plot_outlier_metric_curve`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.plot_outlier_metric_curve)(truth, scores[, ...])     | Plots one outlier scores metric against another one.                                                                                                                             |
| [`rebalance_scores`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.rebalance_scores)(test_scores, test_truth, ...)      | Re-balances the ratio of normal/outlier scores by copying the normal/outliers scores when needed.                                                                                |
| [`rebalancing_normal_outlier_ratio`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.rebalancing_normal_outlier_ratio)(...)               | Rebalance artificially the ratio outlier/(normal + outlier) to the specified percent_outliers.                                                                                   |
| [`render_mpl_table`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.render_mpl_table)(data[, col_width, ...])            | Take a pandas dataframe and represents it with a picture.                                                                                                                        |
| [`smooth_scores`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.smooth_scores)(scores[, window_size, ...])           | Smooth an iterable of score by applying smooth_funct to each window of size window_size.                                                                                         |
| [`split_on_consecutive`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.split_on_consecutive)(arr_to_split, ...)             | Split arr_to_split based on the entries of arr_for_consec.                                                                                                                       |
| [`vlines`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.vlines)(x[, ymin, ymax, marker, ...])                | Plot vlines in a more intuitive way than the default matplotlib version                                                                                                          |
| [`wiggle_scores`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.wiggle_scores)(scores, truth)                        | Sort scores from low to high while keeping truth aligned with it.                                                                                                                |
| [`wiggle_values_keep_order`](_autosummary/oplot.plot_stats.html.md#oplot.plot_stats.wiggle_values_keep_order)(values)                    | Wiggles the values in a list of scores so has to remove any duplicate values while keeping the same order.                                                                       |

### oplot.plot_stats.apply_function_on_consecutive(scores, arr_for_consec, func=<function mean>)

> Apply func to each block of consecutive value in scores if the corresponding values in arr_for_consec are constant
* **Parameters:**
  * **scores** – a list of floats
  * **arr_for_consec** – an array of values defining the blocks
* **Returns:**
  a list the output of func on each block

### oplot.plot_stats.area_under_points(points)

Given a list of pair corresponding to the x and y coordinates of the points, find the
area under the curve of the (simplest) piecewise linear function passing by all the points

```pycon
>>> area_under_points([(0, 1), (1, 1)])
1.0
>>> area_under_points([(0, 1), (1, 2)])
1.5
>>> area_under_points([(0, 1), (1, 2), (2, 2)])
3.5
```

### oplot.plot_stats.cumulative_tn_fp_fn_tp(truth, scores)

Compute efficiently the cumulative tn, fp, fn and tp

### oplot.plot_stats.get_tn_fp_fn_tp(truth, scores, threshold=2)

compute the counts of true negative, false positive, false negative and true positive as predicted
by the outlier score for the given threshold

* **Parameters:**
  * **truth** – a list of 0 and 1’s, 0 meaning normal and 1 meaning outlier
  * **scores** – a list of outlier scores, of same length as truth
  * **threshold** – a float, any score under is predicted as normal and above as outlier
* **Returns:**
  true negative, false positive, false negative, true positive

### oplot.plot_stats.list_mult(l, mult, random_remainder=False)

Extend the multiplication of lists by an integer naturally to float.
EX: [1,2] \* 1.5 = [1,2,1]
If random_remainder is set to True, the decimal part of the new list will be chose at random from l.

### oplot.plot_stats.make_heatmap(matrix_results, tags, rounding=4, fig_size=(20, 20), make_symmetric=False, fill_diag=None, cmap=<matplotlib.colors.LinearSegmentedColormap object>, name='')

Makes a heatmap plot of the matrix_results where the entries are rounded.
If matrix_results is upper or lower diagonal and make_symmetric is set to true,
plot will be made symmetric by copying the strict upper or lower half.

### oplot.plot_stats.make_normal_outlier_timeline(y, scores, y_order=None, vertical_sep=False, saving_path=None, fig_size=(16, 5), name='normal/outlier scores', smooth=False, legend_size=10, title_font_size=10, label_for_y=None, legend_n_cols=1, xticks=None, xticks_labels=None, xticks_rotation=90)

Plots all scores grouped by their y values in order specified by y_order or np.unique(y) is left to None.

* **Parameters:**
  * **scores** – an array of outlier scores
  * **y** – an array of tags, each tag will get its own color on the plot and its name on the legend
    The vertical line will also be grouped according to the tags, in the order given in y_order
  * **fig_size** – the size of the plot
  * **line_width** – the thickness of the line on the plot
* **Returns:**

### oplot.plot_stats.make_tables_tn_fp_fn_tp(truth, scores, threshold_range=None, n_thresholds=10, normalize=False)

Make a table of counts of tn, fp, fn, tp for n_thresholds equally spaced in threshold_range

* **Parameters:**
  * **truth** – a list of 0 and 1’s, 0 meaning normal and 1 meaning outlier
  * **scores** – a list of outlier scores, of same length as truth
  * **threshold_range** – two values in a tuple or list. The thresholds will be picked within these.
  * **n_thresholds** – the number of thresholds to produce
* **Returns:**
  a panda dataframe with rows of the form (threshold, tn, tp, fn, fp)

### oplot.plot_stats.make_tn_fp_fn_tp_tag_lists(truth, scores, threshold, tags=None)

Return a dictionary with the keys being tp, tn, fp and fn and the corresponding values are the indices of the scores/truth/tags
for the given threshold. If a list of tags of the sounds corresponding to each scores is given, the values of the dict will
be those tags rather than indices

### oplot.plot_stats.pair_metrics_to_reference(pair_metrics={'x': 'TPR', 'y': 'FPR'}, outlier_proportion=0.2, label='chance line', base_statistics_dict={'ACC': <function <lambda>>, 'BM': <function <lambda>>, 'F1': <function <lambda>>, 'FDR': <function <lambda>>, 'FNR': <function <lambda>>, 'FOR': <function <lambda>>, 'FPR': <function <lambda>>, 'MK': <function <lambda>>, 'NMCC': <function <lambda>>, 'NPV': <function <lambda>>, 'PPV': <function <lambda>>, 'TNR': <function <lambda>>, 'TPR': <function <lambda>>, 'TS': <function <lambda>>}, synonyms={'ACC': ['accuracy', 'acc'], 'BM': ['informedness', 'bookmaker_informedness', 'bi', 'BI', 'bm'], 'F1': ['f1_score', 'f1', 'F1_score'], 'FDR': ['false_discovery_rate', 'fdr'], 'FNR': ['miss_rate', 'false_negative_rate', 'fnr'], 'FOR': ['false_omission_rate', 'for'], 'FPR': ['fall_out', 'false_positive_rate', 'fpr'], 'MK': ['markedness', 'mk'], 'NMCC': ['normalized_Matthews_correlation_coefficient', 'nmcc'], 'NPV': ['negative_predictive_value', 'npv'], 'PPV': ['precision', 'positive_predictive_value', 'ppv'], 'TNR': ['specificity', 'SPC', 'true_negative_rate', 'selectivity', 'tnr'], 'TPR': ['recall', 'sensitivity', 'true_positive_rate', 'hit_rate', 'tpr'], 'TS': ['threat_score', 'critical_success_index', 'CSI', 'csi', 'ts']})

Utility to compute the reference/chance curve for a pair metrics type curve. Note that for certain combination
of metrics, the curve may be a point.

### oplot.plot_stats.parallel_sort(iterable_list, sort_idx=0)

Sort several lists in iterable_list in parallel, according to the the list of index sort_idx

* **Parameters:**
  * **iterable_list** – list of list, all the lists have the same length
  * **sort_idx** – int, the index of the list to sort by
* **Returns:**
  a list sorted tuples

```pycon
>>> parallel_sort([[2, 3, 1], ['a', 'b', 'c']])
[(1, 2, 3), ('c', 'a', 'b')]
```

```pycon
>>> parallel_sort([[2, 3, 1], ['a', 'b', 'c'], [10, 9, 7]], sort_idx=2)
[(1, 3, 2), ('c', 'b', 'a'), (7, 9, 10)]
```

### oplot.plot_stats.pick_equally_spaced_points(values, n_points)

* **Parameters:**
  * **values** – a list of values
  * **n_points** – the number of indices to choose
* **Returns:**
  a list of indices to choose from the list values in order for these picked values
  to be as equally spaced as possible, starting with the first value and ending with the final value

DO NOT TRUST THIS FUNCTION! It is made only for increasing values and is only somewhat accurate if the values
are “fine” compared to the number of point n_points. It works well for what it is intended: finding equally spaced
points on a precision/recall curve if many points are available on the curve.

```pycon
>>> pick_equally_spaced_points([1,2,3], 3)
array([0, 1, 2])
>>> pick_equally_spaced_points(range(300), 3)
array([  0, 150, 299])
>>> pick_equally_spaced_points([1, 1.1, 1.2, 4, 5, 6], 3)
array([0, 3, 5])
```

### oplot.plot_stats.plot_confusion_matrix(y_true, y_pred, fig=None, ax=None, classes=None, normalize=False, title=None, cmap=<matplotlib.colors.LinearSegmentedColormap object>, saving_path=None, figsize=(10, 10), color_bar=False, plot=True, cm=False)

This function prints and plots the confusion matrix.
Normalization can be applied by setting `normalize=True`.

### oplot.plot_stats.plot_freqs_stats(X, upper_frequency=22050, n_bins=1025, normalized=True)

X is intended to be the list/array of spectra, the function plots the mean, max and min of each frequency.
If normalized, the min/max/mean entries are all divided by the the minimum value in the mean array.

### oplot.plot_stats.plot_outlier_metric_curve(truth, scores, pair_metrics={'x': 'TPR', 'y': 'PPV'}, plot_curve=True, curve_legend_name=None, title=None, plot_table_points_on_curve=False, plot_chance_line=True, plot_table=False, n_points_for_table=10, axis_name_dict=None, saving_root=None, outlier_proportion=None, wiggle=False, table_dpi=300, base_statistics_dict={'ACC': <function <lambda>>, 'BM': <function <lambda>>, 'F1': <function <lambda>>, 'FDR': <function <lambda>>, 'FNR': <function <lambda>>, 'FOR': <function <lambda>>, 'FPR': <function <lambda>>, 'MK': <function <lambda>>, 'NMCC': <function <lambda>>, 'NPV': <function <lambda>>, 'PPV': <function <lambda>>, 'TNR': <function <lambda>>, 'TPR': <function <lambda>>, 'TS': <function <lambda>>}, synonyms={'ACC': ['accuracy', 'acc'], 'BM': ['informedness', 'bookmaker_informedness', 'bi', 'BI', 'bm'], 'F1': ['f1_score', 'f1', 'F1_score'], 'FDR': ['false_discovery_rate', 'fdr'], 'FNR': ['miss_rate', 'false_negative_rate', 'fnr'], 'FOR': ['false_omission_rate', 'for'], 'FPR': ['fall_out', 'false_positive_rate', 'fpr'], 'MK': ['markedness', 'mk'], 'NMCC': ['normalized_Matthews_correlation_coefficient', 'nmcc'], 'NPV': ['negative_predictive_value', 'npv'], 'PPV': ['precision', 'positive_predictive_value', 'ppv'], 'TNR': ['specificity', 'SPC', 'true_negative_rate', 'selectivity', 'tnr'], 'TPR': ['recall', 'sensitivity', 'true_positive_rate', 'hit_rate', 'tpr'], 'TS': ['threat_score', 'critical_success_index', 'CSI', 'csi', 'ts']}, return_rauc=True, add_point_left=None, add_point_right=None)

Plots one outlier scores metric against another one. The metrics name can be any names in the base_statistics_dict
or the synonyms dict. The chance line/curve is automatically computed and displayed along with a table
of equally spaced point on the curve.

* **Parameters:**
  * **truth** – an array of 0/1, the ground truth: 0 for normal, 1 for outlier
  * **scores** – the scores as predicted by our model. Higher scores is expected to correspond to outliers.
  * **pair_metrics** – A dictionary with two keys, one for each of the metrics to represent. (x/y on the x/y axis)
  * **plot_curve** – boolean, whether to plot the curve
  * **curve_legend_name** – the name of the curve as displayed in the legend
  * **title** – the title of the curve, by default the name of the metrics
  * **plot_table_points_on_curve** – whether to display dots on the rauc curve corresponding to points in the table
  * **plot_chance_line** – boolean, whether or not the display the chance line
  * **plot_table** – boolean, whether or not to plot the table, useful to share nice pics with customers
  * **n_points_for_table** – int, the number of equally spaced points for the table
  * **axis_name_dict** – a dictionary specifying the name to display on the x/y axis. If set to None, the names in
    pair_metrics are used
  * **saving_root** – if set, path to the folder where the pictures will be saved.
  * **outlier_proportion** – None or a float between 0 and 1. If a float is chosen either the normal scores or the
    anomaly scores will be copied over to achieve the requested proportion of outlier
  * **wiggle** – boolean, whether the scores will be slightly modified in order to avoid duplicate. Can
    help in drawing the curve when too many scores are the same. Most often
    the problem wiggle_scores solves arise from using sklearn OneClassSVM for the scores
    computation
  * **table_dpi** – int, the higher the finer the pic
  * **base_statistics_dict** – the dictionary of possible metrics with the functions computing the metrics from
    the tn_fp_fn_tp counts. See above.
  * **synonyms** – a dictionary containing the synonymous, allowing the user to refer to the metrics in different
    terms
  * **return_rauc** – boolean, whether or not to return the area under the curve

### oplot.plot_stats.rebalance_scores(test_scores, test_truth, outlier_proportion)

Re-balances the ratio of normal/outlier scores by copying the normal/outliers scores when needed.
This is useful to compute real life precision/recall and other such metrics when the actual proportion
of outlier/normal is known but not achieved in the test set.

### oplot.plot_stats.rebalancing_normal_outlier_ratio(normal_scores, outlier_scores, percent_outliers)

Rebalance artificially the ratio outlier/(normal + outlier) to the specified percent_outliers.
Does this by copying data points, use with caution!

* **Parameters:**
  * **normal_scores**
  * **outlier_scores**
  * **percent_outliers**
* **Returns:**

### oplot.plot_stats.render_mpl_table(data, col_width=3.0, row_height=0.625, font_size=14, header_color='#40466e', row_colors=['#f1f1f2', 'w'], edge_color='w', bbox=[0, 0, 1, 1], header_columns=0, ax=None, path_to_save=None, round_decimals=3, cols_to_round=(), cols_to_int='all_other', dpi=300, \*\*kwargs)

Take a pandas dataframe and represents it with a picture. This allows to save a .png version of the dataframe.

### oplot.plot_stats.smooth_scores(scores, window_size=2, window_step=None, smooth_func=<function mean>)

Smooth an iterable of score by applying smooth_funct to each window of size window_size.
If scores is smaller than window_size, an empty list is returned.

* **Parameters:**
  * **scores** – list, the scores to smooth
  * **window_size** – int, the size of the window
  * **smooth_funct** – function, the function applied to the windows
* **Returns:**
  a new list of scores

```pycon
>>> list(smooth_scores([1], window_size=2))
[]
>>> list(smooth_scores([1, 2], window_size=2))
[np.float64(1.5)]
>>> list(smooth_scores([1, 2, 3], window_size=2, window_step=1, smooth_func=np.max))
[np.int64(2), np.int64(3)]
```

### oplot.plot_stats.split_on_consecutive(arr_to_split, arr_for_consec)

Split arr_to_split based on the entries of arr_for_consec. Each segment of consecutive
equal entries in arr_for_consec will induce a split

```pycon
>>> split_on_consecutive([1, 1, 2], [1, 1, 2])
[array([1, 1]), array([2])]
>>> split_on_consecutive(['a', 'b', 'c', 'd', 'e', 'f', 'g'], [1, 1, 2, 1, 1, 1, 3])
[array(['a', 'b'], dtype='<U1'), array(['c'], dtype='<U1'), array(['d', 'e', 'f'], dtype='<U1'), array(['g'], dtype='<U1')]
```

### oplot.plot_stats.vlines(x, ymin=0, ymax=None, marker='o', marker_kwargs=None, colors='k', linestyles='solid', label='', data=None, \*\*kwargs)

Plot vlines in a more intuitive way than the default matplotlib version

### oplot.plot_stats.wiggle_scores(scores, truth)

Sort scores from low to high while keeping truth aligned with it. The original values
in scores which are present multiple times are spread out equally between their value and
the next larger score.

* **Parameters:**
  * **scores** – a list of scores
  * **truth** – a list of 0/1, for normal/abnormal
* **Returns:**
  scores and truth list sorted from low to high score and where the scores have been
  wiggled

```pycon
>>> wiggle_scores([1, 1, 2], [0, 0, 0])
(array([1. , 1.5, 2. ]), array([0, 0, 0]))
```

```pycon
>>> wiggle_scores([4, 1, 1, 2], [1, 0, 0, 0])
(array([1. , 1.5, 2. , 4. ]), array([0, 0, 0, 1]))
```

### oplot.plot_stats.wiggle_values_keep_order(values)

Wiggles the values in a list of scores so has to remove any duplicate values while keeping the same order.
This is intended to use with plot_outlier_metric_curve in order to smooth the curve in situations where scores
are repeating a lot

```pycon
>>> scores = [1, 1, 2, 3, 3, 4, 5, 5]
>>> wiggle_values_keep_order(scores)
array([1. , 1.5, 2. , 3. , 3.5, 4. , 5. , 5.5])
```

* **Parameters:**
  **values** – a list of floats in general
* **Returns:**
  a new list of float, where the values have been moved around a little, without altering their order


# _autosummary/oplot.sequences.html.md

# oplot.sequences

Plotting sequences

### Functions

| [`bars`](_autosummary/oplot.sequences.html.md#oplot.sequences.bars)(data[, y, x, hue, density_line, ...])   | Create a customizable barplot with optional zero replacement and an overlayed density (smoothed) line.   |
|-----------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| [`fill_zeros`](_autosummary/oplot.sequences.html.md#oplot.sequences.fill_zeros)(array, fill_val)                  | Replace zeros in the input array with the specified fill value.                                          |

### oplot.sequences.bars(data, y=None, `*`, x=None, hue=None, density_line=False, figsize=(18, 5), dodge=False, width=1, x_ticks=None, title=None, x_label=None, y_label=None, zero_thickness=None, barplot_kwargs=(), density_sigma=20, density_line_kwargs=(('color', 'black'),), ax=None)

Create a customizable barplot with optional zero replacement and an overlayed density (smoothed) line.

This function generates a seaborn barplot using the provided y values and an optional DataFrame.
The y values can be given directly as an array or specified by a column name (or index) in ‘data’.
If zero_thickness is enabled, any zero values in the y data are replaced with a small value
(computed as a fraction of the y-range) so that they are visibly rendered when a hue grouping or x values
are provided. The x values are taken from the column specified by ‘x’ (if provided), or default to a range
matching the length of y. Optionally, a smoothed density line is overlayed by applying a Gaussian filter
(with sigma controlled by density_sigma) to the y data, with additional styling provided via density_line_kwargs.

* **Parameters:**
  * **data** (*pandas.DataFrame* *or* *None*) – DataFrame containing the data for plotting or the y array to be plotted itself (in which case, the y argument should be None).
  * **y** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *,* [*int*](https://docs.python.org/3/builtins/functions.html#int) *, or* *array-like*) – Either a column name (or index) to select the y values from ‘data’, or an array-like of y-axis values.
  * **x** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *,* [*int*](https://docs.python.org/3/builtins/functions.html#int) *, or* *None* *,* *optional*) – Column name (or index) to use for x-axis values from ‘data’. If None, x values default to range(len(y)).
  * **hue** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *or* *None* *,* *optional*) – Column name in ‘data’ used for hue grouping (default is None).
  * **density_line** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool) *,* *optional*) – If True, overlays a smoothed density line on the barplot computed from the y values
    (default is False).
  * **figsize** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)]) – Size of the figure as (width, height) (default is (18, 5)).
  * **dodge** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool) *,* *optional*) – Whether to dodge the bars when grouping by hue (default is False).
  * **width** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Width of the bars (default is 1).
  * **x_ticks** (*array-like* *or* *None* *,* *optional*) – Custom positions for x-axis ticks. If None and x is not specified, ticks are removed.
  * **title** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *or* *None* *,* *optional*) – Title of the plot (default is None).
  * **x_label** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *or* *None* *,* *optional*) – Label for the x-axis (default is None).
  * **y_label** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *or* *None* *,* *optional*) – Label for the y-axis (default is None).
  * **zero_thickness** ([`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Value used to replace zero values in the y data. If None, a replacement is activated
    when either x or hue is provided. If set to True, a default factor of 0.02 is used; if 0 or False,
    zero replacement is disabled.
  * **barplot_kwargs** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Additional keyword arguments to pass to seaborn.barplot.
  * **density_sigma** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Sigma parameter for the Gaussian filter used to smooth the y values for the density line
    (default is 20).
  * **density_line_kwargs** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Additional keyword arguments for styling the density line (default is { ‘color’: ‘black’ }).
  * **ax** (*matplotlib.axes.Axes* *or* *None* *,* *optional*) – Axes object to draw the plot onto, otherwise creates a new figure and axes (default is None).
* **Returns:**
  The Axes object containing the final plot.
* **Return type:**
  matplotlib.axes.Axes

### oplot.sequences.fill_zeros(array, fill_val)

Replace zeros in the input array with the specified fill value.

* **Parameters:**
  * **array** (`ndarray`) – Input array.
  * **fill_val** (*scalar*) – Value to replace zeros with.
* **Returns:**
  Array with zeros replaced by fill_val.
* **Return type:**
  np.ndarray


# _autosummary/oplot.ui_scores_mapping.html.md

# oplot.ui_scores_mapping

Functions to create and plot outlier scores (or other) in a fixed bounded range. Intended to use to
show the results of an outlier algorithm in a user friendly UI

### Functions

| [`between_percentiles_mean`](_autosummary/oplot.ui_scores_mapping.html.md#oplot.ui_scores_mapping.between_percentiles_mean)(scores[, ...])          | Get the mean of the scores between the specified percentiles                                                                                                                                                            |
|---------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`make_bottom_part`](_autosummary/oplot.ui_scores_mapping.html.md#oplot.ui_scores_mapping.make_bottom_part)(base, max_score, min_score)     | The base has to be between 0 and 1, strictly.                                                                                                                                                                           |
| [`make_linear_part`](_autosummary/oplot.ui_scores_mapping.html.md#oplot.ui_scores_mapping.make_linear_part)(max_score, min_score)           |                                                                                                                                                                                                                         |
| [`make_top_part`](_autosummary/oplot.ui_scores_mapping.html.md#oplot.ui_scores_mapping.make_top_part)(base, max_score, min_score)        | The base has to be between 0 and 1, strictly.                                                                                                                                                                           |
| [`make_ui_score_mapping`](_autosummary/oplot.ui_scores_mapping.html.md#oplot.ui_scores_mapping.make_ui_score_mapping)(min_lin_score, ...[, ...]) | Plot a sigmoid function to map outlier scores to (by default) the range (0, 10) The function is not only continuous but also smooth and the radius of the corners are controlled by the floats top_base and bottom_base |
| [`tune_ui_map`](_autosummary/oplot.ui_scores_mapping.html.md#oplot.ui_scores_mapping.tune_ui_map)(scores[, truth, all_normal, ...])    | Construct a ui scores map spreading out the scores between 0 and 10, where high means normal.                                                                                                                           |

### oplot.ui_scores_mapping.between_percentiles_mean(scores, min_percentile=0.45, max_percentile=0.55)

Get the mean of the scores between the specified percentiles

### oplot.ui_scores_mapping.make_bottom_part(base, max_score, min_score)

The base has to be between 0 and 1, strictly.
The function will be of the form -base \*\* (-x + t) + C, where t and C
are the two constants to solve for. The constraints are continuity and
smoothness at max_score when pieced with the linear part

### oplot.ui_scores_mapping.make_linear_part(max_score, min_score)

* **Parameters:**
  * **bottom** – the proportion of the graph used for the bottom “sigmoid”
  * **middle** – the proportion of the graph used for the middle linear part
  * **top** – the proportion of the graph used for the top “sigmoid”
  * **max_score** – the maximum score seen on train
  * **min_score** – the minimum score seen on train
* **Returns:**
  the linear part of the ui score mapping

### oplot.ui_scores_mapping.make_top_part(base, max_score, min_score)

The base has to be between 0 and 1, strictly.
The function will be of the form -base \*\* (-x + t) + C, where t and C
are the two constants to solve for. The constraints are continuity and
smoothness at max_score when pieced with the linear part

### oplot.ui_scores_mapping.make_ui_score_mapping(min_lin_score, max_lin_score, top_base=2, bottom_base=2, max_score=10, reverse=False)

Plot a sigmoid function to map outlier scores to (by default) the range (0, 10)
The function is not only continuous but also smooth and the radius of the corners are controlled by the floats
top_base and bottom_base

* **Parameters:**
  * **min_lin_score** – float, the minimum scores which is map with a linear function
  * **max_lin_score** – float, the maximum scores which is map with a linear function
  * **top_base** – float, the base of the exponential function on top of the linear part
  * **bottom_base** – float, the base of the exponential function on the bottom of the linear part
  * **max_score** – float, the upper bound of the function
  * **reverse** – boolean, whether to mirror the function along its center
* **Returns:**
  a mapping, sigmoid like

———————— Example of use: —————————

from oplot.ui_scores_mapping import make_ui_score_mapping
import numpy as np
import matplotlib,pyplot as plt

sigmoid_map = make_ui_score_mapping(min_lin_score=1,
: max_lin_score=9,
  top_base=2,
  bottom_base=2,
  max_score=10)

x = np.linspace(-5, 15, 100)
plt.plot(x, [sigmoid_map(i) for i in x])

### oplot.ui_scores_mapping.tune_ui_map(scores, truth=None, all_normal=True, min_percentile_normal=0.25, max_percentile_normal=0.75, min_percentile_abnormal=0.25, max_percentile_abnormal=0.75, lower_base=10, upper_base=10, abnormal_fact=2)

Construct a ui scores map spreading out the scores between 0 and 10, where high means normal. Scores is
an array of raw stroll scores. NOTE: it assumes large scores means abnormal, small means normal!! Need to adapt
otherwise.

LOWERING the default range for the normal scores from [0.25, 0.75] to say [0., 0.25] will DECREASE the average
quality score of normal sounds.

INCREASING the range for the abnormal scores from [0.25, 0.75] to say [0.5, 1.0] will DECREASE the average quality
score of abnormal sounds.


# _autosummary/oplot.util.html.md

# oplot.util

Utils

### Functions

| [`cast_inputs`](_autosummary/oplot.util.html.md#oplot.util.cast_inputs)(\*args_cast, \*\*kwargs_cast)         | Creates a decorator that casts the arguments and keyword arguments of a function according to specified casting functions.                                                      |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`fixed_step_chunker`](_autosummary/oplot.util.html.md#oplot.util.fixed_step_chunker)(it, chk_size[, chk_step, ...]) | a function to get (an iterator of) segments (bt, tt) of chunks from an iterator (or list) of the for [it_1, it_2...], given a chk_size, chk_step, and a start_at and a stop_at. |
| [`float_to_timestamp`](_autosummary/oplot.util.html.md#oplot.util.float_to_timestamp)(floats[, reference_time])      | Convert an array-like of floats (days since reference datetime) back to Timestamps.                                                                                             |
| [`timestamp_to_float`](_autosummary/oplot.util.html.md#oplot.util.timestamp_to_float)(timestamps[, reference_time])  | Convert an array-like of Timestamps to absolute floats representing days since a fixed reference datetime.                                                                      |

### oplot.util.cast_inputs(\*args_cast, \*\*kwargs_cast)

Creates a decorator that casts the arguments and keyword arguments of a function
according to specified casting functions.

### Parameters

\*\*kwargs_cast
```rst
dict of callables
```

: Mapping of keyword argument names to casting functions.

### Returns

### oplot.util.fixed_step_chunker(it, chk_size, chk_step=None, start_at=None, stop_at=None, return_tail=False)

a function to get (an iterator of) segments (bt, tt) of chunks from an iterator (or list)
of the for [it_1, it_2…], given a chk_size, chk_step, and a start_at and a stop_at.
The start_at, stop_at act like slices indices for a list: start_at is included and stop_at is excluded

* **Parameters:**
  * **it** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)) – iterator of elements of any type
  * **chk_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – length of the chunks
  * **chk_step** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – step between chunks
  * **start_at** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – index of the first term of the iterator at which we begin building the chunks (inclusive)
  * **stop_at** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – index of the last term from the iterator included in the chunks
  * **return_tail** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – if set to false, only the chunks with max element with index less than stop_at are yielded
    if set to true, any chunks with minimum index value no more than stop_at are returned but they contain
    term with index no more than stop_at
* **Returns:**
  an iterator of the chunks

1. If stop_at is not None and return_tail is False:
   will return all full chunks with maximum element index less than stop_at
   or until the iterator is exhausted. Only full chunks are returned here.
2. If stop_at is not None and return_tail is True:
   will return all full chunks as above along with possibly cut off chunks
   containing one term whose index is stop_at-1 or one (last) term which is the
   last element of it
3. If stop_at is None and return_tail is False:
   will return all full chunks with maximum element index less or equal to the last
   element of it
4. If stop_at is None and return_tail is True:
   will return all full chunks with maximum element index less or equal to the last
   element of it plus cut off chunks whose maximum term index is the last term of it

> ### Examples

> ```pycon
> >>> list(fixed_step_chunker([1,2,3,4,5,6,7], chk_size=3, chk_step=2))
> [[1, 2, 3], [3, 4, 5], [5, 6, 7]]
> ```

> Testing chk_step < chk_size with return_tail=TRUE, stop and start_at PRESENT
> and stop_at SMALLER than the largest index of it

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=1, start_at=2, stop_at=5, return_tail=True)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[3, 4, 5], [4, 5], [5]]
> ```

> Testing chk_step < chk_size with return_tail=FALSE, stop and start_at PRESENT
> and stop_at SMALLER than the largest index of it

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=1, start_at=2, stop_at=5, return_tail=False)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[3, 4, 5]]
> ```

> Testing chk_step < chk_size with return_tail=TRUE, stop and start_at PRESENT
> and stop_at LARGER than the largest index of it

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=1, start_at=1, stop_at=20, return_tail=True)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6, 7], [6, 7, 8], [7, 8, 9], [8, 9, 10], [9, 10, 11], [10, 11, 12], [11, 12, 13], [12, 13, 14], [13, 14, 15], [14, 15, 16], [15, 16], [16]]
> ```

> Testing chk_step < chk_size with return_tail=FALSE, stop and start_at PRESENT
> and stop_at LARGER than the largest index of it

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=1, start_at=1, stop_at=20, return_tail=False)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6, 7], [6, 7, 8], [7, 8, 9], [8, 9, 10], [9, 10, 11], [10, 11, 12], [11, 12, 13], [12, 13, 14], [13, 14, 15], [14, 15, 16]]
> ```

> Testing chk_step = chk_size with return_tail=TRUE, stop and start_at PRESENT
> and stop_at SMALLER than the largest index of it

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=3, start_at=1, stop_at=7, return_tail=True)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[2, 3, 4], [5, 6, 7]]
> ```

> Testing chk_size > len(it) with return_tail=False, no stop_at or start_at

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=30, chk_step=3, start_at=None, stop_at=None, return_tail=False)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> []
> ```

> Testing chk_size > len(it) with return_tail=True, no stop_at or start_at

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=30, chk_step=3, start_at=None, stop_at=None, return_tail=True)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], [7, 8, 9, 10, 11, 12, 13, 14, 15, 16], [10, 11, 12, 13, 14, 15, 16], [13, 14, 15, 16], [16]]
> ```

> Testing chk_step > chk_size with return_tail=TRUE, stop and start_at PRESENT
> and stop_at SMALLER than the largest index of it

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=4, start_at=1, stop_at=7, return_tail=True)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[2, 3, 4], [6, 7]]
> ```

> Testing chk_step > chk_size with return_tail=FALSE, stop and start_at PRESENT
> and stop_at SMALLER than the largest index of it

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=4, start_at=1, stop_at=7, return_tail=False)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[2, 3, 4]]
> ```

> Testing chk_step > chk_size with return_tail=FALSE, stop and start_at NOT PRESENT

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=4, start_at=None, stop_at=None, return_tail=False)
> >>> it = list(range(1, 17, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[1, 2, 3], [5, 6, 7], [9, 10, 11], [13, 14, 15]]
> ```

> Testing chk_step > chk_size with return_tail=TRUE, stop and start_at NOT PRESENT

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=4, start_at=None, stop_at=None, return_tail=True)
> >>> it = list(range(1, 19, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[1, 2, 3], [5, 6, 7], [9, 10, 11], [13, 14, 15], [17, 18]]
> ```

> Testing chk_step > chk_size with return_tail=TRUE, stop and start_at NOT PRESENT
> with negative values in the iterator

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=4, start_at=None, stop_at=None, return_tail=True)
> >>> it = list(range(-10, 19, 1))
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [[-10, -9, -8], [-6, -5, -4], [-2, -1, 0], [2, 3, 4], [6, 7, 8], [10, 11, 12], [14, 15, 16], [18]]
> ```

> Testing chk_step > chk_size with return_tail=TRUE, stop and start_at NOT PRESENT
> with items of various types in the iterator

> ```pycon
> >>> f = lambda it: fixed_step_chunker(it, chk_size=3, chk_step=2, start_at=None, stop_at=None, return_tail=True)
> >>> it = ['a', 3, -10, 9.2, str, [1,2,3], set([10,20])]
> >>> A = list(f(it)); B = list(f(iter(it)));  # trying the function on it (a list) and iter(it) (and iterator)
> >>> assert A == B  # it and iter(it) should give the same thing!
> >>> A  # and that thing is:
> [['a', 3, -10], [-10, 9.2, <class 'str'>], [<class 'str'>, [1, 2, 3], {10, 20}], [{10, 20}]]
> ```

### oplot.util.float_to_timestamp(floats, reference_time=Timestamp('1970-01-01 00:00:00'))

Convert an array-like of floats (days since reference datetime) back to Timestamps.

### Parameters

reference_time
```rst
pd.Timestamp, optional
```

: The fixed reference datetime (default: ‘1970-01-01’).

### Returns

### oplot.util.timestamp_to_float(timestamps, reference_time=Timestamp('1970-01-01 00:00:00'))

Convert an array-like of Timestamps to absolute floats representing days
since a fixed reference datetime.

### Parameters

reference_time
```rst
pd.Timestamp, optional
```

: The fixed reference datetime (default: ‘1970-01-01’).

### Returns


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 18:02 UTC** from commit 3f616d8 on branch master, for **oplot 0.1.31** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 3f616d8fb6dabe72c7db3e9b0187f0578078f16e |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/oplot          |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/oplot                                                                  |
| Run          | 51401092220                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 613d9666ce93aa7c6a4d7c23a2f661582ca3ba11 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme pydata_sphinx_theme) |
| accent        | #614497                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.1.31, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/oplot && cd oplot
git checkout 3f616d8fb6dabe72c7db3e9b0187f0578078f16e
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


