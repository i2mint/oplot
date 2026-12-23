"""Plotting matrices and matrix-structured data"""

from typing import Union, Tuple

import matplotlib.patches as patches
import matplotlib.pylab as plt
from matplotlib.font_manager import FontProperties

import pandas as pd
import numpy as np


def xy_boxplot(X, y=None, col_labels=None, grid_size=None):
    """Boxplot of X (sklearn-like) data, grouped by y (if given)"""
    if y is None:
        n_cols = X.shape[1]
        plt.boxplot(X)
        if col_labels is not None:
            assert n_cols == len(col_labels), (
                "the number of items in col_labels should be equal to the num of cols"
            )
            plt.xticks(list(range(1, n_cols + 1)), col_labels)
    else:
        unik_ys = np.unique(y)
        n_unik_ys = len(unik_ys)
        if grid_size is None:
            grid_size = (
                int(np.ceil(np.sqrt(n_unik_ys))),
                int(np.floor(np.sqrt(n_unik_ys))),
            )
        for i, yy in enumerate(unik_ys, 1):
            lidx = y == yy
            XX = X[lidx, :]
            plt.subplot(grid_size[0], grid_size[1], i)
            xy_boxplot(XX, col_labels=col_labels)
            plt.gca().set_title(yy)


def vlines_ranges(X, aggr=("min", "median", "max"), axis=0, **kwargs):
    """vlines plot statistics of X matrix data"""
    if isinstance(aggr, int):
        if aggr == 2:
            aggr = ("min", "max")
        elif aggr == 3:
            aggr = ("min", "median", "max")
    assert len(aggr) >= 2, "aggr must have at least 2 elements"

    lo_val = getattr(np, aggr[0])(X, axis=axis)
    hi_val = getattr(np, aggr[-1])(X, axis=axis)
    x = np.arange(len(lo_val))
    plt.vlines(x, ymin=lo_val, ymax=hi_val, **kwargs)
    if len(aggr) > 2:
        markers = "oxsd"
        for i, a in enumerate(aggr[1:-1]):
            plt.plot(x, getattr(np, a)(X, axis=axis), markers[i], **kwargs)


def vlines_of_matrix(
    X,
    y=None,
    col_labels=None,
    padding=0.05,
    y_lim=None,
    col_label_rotation=0,
    ax=None,
    figsize=None,
    alpha=1,
):
    if y is None:
        if figsize is not None:
            plt.figure(figsize=figsize)
        if ax is None:
            ax = plt.gca()
        n_items, n_cols = X.shape
        if col_labels is not None:
            assert len(col_labels) == n_cols, (
                "number of col_labels didn't match the number of columns in the input matrix"
            )

        for i in range(n_cols):
            ax.vlines(
                np.linspace(i + padding, i + 1 - padding, n_items),
                0,
                np.ravel(X[:, i]),
                colors="k",
                alpha=alpha,
            )
            ax.hlines(0, i + padding, i + 1 - padding, colors="b", alpha=1)

        if y_lim is not None:
            ax.y_lim = plt.ylim(y_lim)
        else:
            ax.y_lim = plt.ylim()

        if col_labels is not None:
            plt.xticks(np.arange(n_cols) + 0.5, col_labels, rotation=col_label_rotation)
        else:
            plt.xticks([])

        ax.set_facecolor("w")
        plt.grid("off", axis="x")
    else:
        item_labels = np.unique(y)
        n_item_labels = len(item_labels)

        f, ax_list = plt.subplots(n_item_labels, sharex=True, sharey=True)
        if figsize is not None:
            if isinstance(figsize, (float, int)):
                figsize = (figsize, figsize)
            f.set_figwidth(figsize[0])
            f.set_figheight(figsize[1])

        for i, item_label in enumerate(item_labels):
            ax = ax_list[i]
            lidx = y == item_label
            x = X[lidx, :]
            vlines_of_matrix(x, col_labels=col_labels, y_lim=(0, 1), ax=ax, alpha=alpha)
            plt.yticks([])
            ax.set_ylabel(item_label)


def _label_what_fits(axis, labels, *, length):
    """Ticks for ``labels``, or for every n-th of them if ``length`` (in inches) is short"""
    labels = [str(label).replace("$", r"\$") for label in labels]  # not as math
    font_size = FontProperties(size=plt.rcParams[f"{axis.axis_name}tick.labelsize"])
    size = font_size.get_size_in_points()
    if axis.axis_name == "x":  # side by side: what counts is the width of the text
        size *= max([1, *(0.7 * len(label) for label in labels)])
    n_that_fit = max(1, int(length * 72 / size))
    step = -(-len(labels) // n_that_fit) or 1
    axis.set_ticks(range(0, len(labels), step), labels[::step])


def heatmap(
    X,
    y=None,
    col_labels=None,
    figsize=None,
    cmap=None,
    return_gcf=False,
    ax=None,
    xlabel_top=True,
    ylabel_left=True,
    xlabel_bottom=True,
    ylabel_right=True,
    **kwargs,
):
    """Heatmap plot of (X, y) sklearn-like data

    The rows and columns of a ``DataFrame`` are labeled with its index and its columns,
    unless ``y`` or ``col_labels`` are given (``col_labels=False`` for no column labels).
    When there are too many to be read, only every n-th is written. The room there is, is
    that of the axes at the time of the call: lay the figure out before, not after.
    An ``extent`` gives the axes other coordinates, so these labels are left out then.
    Labels are on both sides; ``ylabel_right=False`` keeps them off a plot to the right.

    Draws on ``ax`` if given. If not, draws on a new figure of size ``figsize``, or on
    the current one if ``figsize`` is ``False``.

    >>> _, ax = plt.subplots()
    >>> heatmap(pd.DataFrame({"A": [1, 2], "B": [3, 4]}, index=["x", "y"]), ax=ax)
    >>> [tick.label1.get_text() for tick in ax.xaxis.get_major_ticks()]
    ['A', 'B']
    >>> [tick.label1.get_text() for tick in ax.yaxis.get_major_ticks()]
    ['x', 'y']
    >>> plt.close()
    """
    df_row_labels = df_col_labels = None
    if isinstance(X, pd.DataFrame) and kwargs.get("extent") is None:
        df_row_labels = list(X.index)
        df_col_labels = list(X.columns) if col_labels is None else None
    X = np.array(X)
    n_items, n_cols = X.shape
    if col_labels is None or col_labels is False:
        col_labels = []
    else:
        assert len(col_labels) == n_cols, (
            "col_labels length should be the same as the number of columns in the matrix"
        )

    if figsize is None:
        x_size, y_size = X.shape
        if x_size >= y_size:
            figsize = (6, min(18, 6 * x_size / y_size))
        else:
            figsize = (min(18, 6 * y_size / x_size), 6)

    if cmap is None:
        if X.min(axis=0).min(axis=0) < 0:
            cmap = "RdBu_r"
        else:
            cmap = "hot_r"

    kwargs["cmap"] = cmap
    kwargs = dict(kwargs, interpolation="nearest", aspect="auto")

    if ax is None:
        if figsize is not False:
            plt.figure(figsize=figsize)
        ax = plt.gca()
        plt.sci(ax.imshow(X, **kwargs))  # the image that plt.colorbar() is about
    else:
        ax.imshow(X, **kwargs)
    ax.grid(False)
    ax_width, ax_height = ax.bbox.size / ax.figure.dpi

    if y is not None:
        y = np.array(y)
        assert all(sorted(y) == y), "This will only work if your row_labels are sorted"

        unik_ys, unik_ys_idx = np.unique(y, return_index=True)
        for u, i in zip(unik_ys, unik_ys_idx):
            ax.hlines(
                i - 0.5,
                0 - 0.5,
                n_cols - 0.5,
                colors="b",
                linestyles="dotted",
                alpha=0.5,
            )
        ax.hlines(
            n_items - 0.5,
            0 - 0.5,
            n_cols - 0.5,
            colors="b",
            linestyles="dotted",
            alpha=0.5,
        )
        ax.set_yticks(
            unik_ys_idx + np.diff(np.hstack((unik_ys_idx, n_items))) / 2, unik_ys
        )
    elif df_row_labels is not None:
        _label_what_fits(ax.yaxis, df_row_labels, length=ax_height)

    if df_col_labels is not None:
        _label_what_fits(ax.xaxis, df_col_labels, length=ax_width)
    else:
        ax.set_xticks(range(len(col_labels)), col_labels)

    ax.xaxis.set_tick_params(labeltop=xlabel_top, labelbottom=xlabel_bottom)
    ax.yaxis.set_tick_params(labelleft=ylabel_left, labelright=ylabel_right)

    if return_gcf:
        return ax.figure.figure  # (that of a subfigure is the whole figure)


def labeled_heatmap(X, y=None, col_labels=None):
    n_items, n_cols = X.shape
    if col_labels is not None:
        assert len(col_labels) == n_cols, (
            "col_labels length should be the same as the number of columns in the matrix"
        )

    heatmap(X, cmap="hot_r")

    assert all(sorted(y) == y), "This will only work if your row_labels are sorted"

    unik_ys, unik_ys_idx = np.unique(y, return_index=True)
    for u, i in zip(unik_ys, unik_ys_idx):
        plt.hlines(
            i - 0.5, 0 - 0.5, n_cols - 0.5, colors="b", linestyles="dotted", alpha=0.5
        )
    plt.hlines(
        n_items - 0.5, 0 - 0.5, n_cols - 0.5, colors="b", linestyles="dotted", alpha=0.5
    )
    plt.yticks(unik_ys_idx + np.diff(np.hstack((unik_ys_idx, n_items))) / 2, unik_ys)

    if col_labels is not None:
        assert len(col_labels) == n_cols, (
            "col_labels length should be the same as the number of columns in the matrix"
        )
        plt.xticks(list(range(len(col_labels))), col_labels)
    else:
        plt.xticks([])
    plt.gca().xaxis.set_tick_params(labeltop="on")


DFLT_MAX_FIGSIZE = 11


def get_figsize_to_fit(shape: tuple[int, int], max_size=DFLT_MAX_FIGSIZE):
    """
    Calculate a proportional figsize based on the dimensions of the dataframe, with the larger dimension
    capped at `max_size`.

    Parameters:
    - shape: shape of the matrix (rows, cols).
    - max_size: The maximum size for the larger dimension (default 9).

    Returns:
    - A tuple representing the figsize (width, height).
    """
    rows, cols = shape

    # Ratio of width to height
    aspect_ratio = cols / rows if rows > 0 else 1  # Avoid divide by zero

    # Determine which dimension is the largest and scale accordingly
    if cols > rows:
        width = max_size
        height = max_size / aspect_ratio
    else:
        height = max_size
        width = max_size * aspect_ratio

    return (min(width, max_size), min(height, max_size))


def heatmap_sns(
    df: pd.DataFrame,
    *,
    cmap: str = "Oranges",
    xlabel: str = None,
    ylabel: str = None,
    xlabel_fontsize: int = 12,
    ylabel_fontsize: int = 12,
    x_tick_fontsize: int = 10,
    y_tick_fontsize: int = 10,
    figsize: int | tuple[int, int] = DFLT_MAX_FIGSIZE,
    x_tick_rotation: int = 90,
    y_tick_rotation: int = 0,
    show_colorbar: bool = False,
    vert_lines: int | list = 5,
    horiz_lines: int | list = 5,
    linewidths: float = 0.5,
    linecolor: str = "white",
    major_line_color: str = "#D3D3D3",
    major_line_style: str = "-",
    vmin: float = 0.2,  # To enhance contrast in color mapping
    vmax: float = 1,  # To enhance contrast in color mapping
):
    """
    A reusable heatmap function to visualize numerical dataframes with customizable options, including adding
    vertical and horizontal lines for better readability.

    Parameters:
    - df: The dataframe to plot.
    - cmap: The color map to use (default "Oranges").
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
    - linecolor: Color of the grid lines (default "white").
    - major_line_color: Color of major grid lines (default "#D3D3D3").
    - major_line_style: Style of major grid lines (default "-").
    - vmin: Minimum color value for heatmap (default 0.2 for better contrast).
    - vmax: Maximum color value for heatmap (default 1 for better contrast).


    >>> import numpy as np
    >>> import pandas as pd
    >>> df = pd.DataFrame(np.random.rand(20, 10), columns=list('ABCDEFGHIJ'))

    Using default vertical and horizontal lines every 5 rows and columns
    >>> heatmap_sns(df)  # doctest: +SKIP

    Customizing the intervals for vertical and horizontal lines

    >>> heatmap_sns(df, vert_lines=3, horiz_lines=[4, 8, 12])  # doctest: +SKIP

    Specifying exact positions for vertical and horizontal lines

    >>> heatmap_sns(df, vert_lines=[2, 5, 8], horiz_lines=[1, 6, 11], cmap="Blues", show_colorbar=True)  # doctest: +SKIP

    """

    import seaborn as sns

    if isinstance(figsize, int):
        max_figsize = figsize
        figsize = get_figsize_to_fit(df.shape, max_size=max_figsize)

    plt.figure(figsize=figsize)

    # Create the heatmap with contrast settings for better cell visibility
    sns.heatmap(
        df,
        cmap=cmap,
        linewidths=linewidths,
        linecolor=linecolor,
        cbar=show_colorbar,
        vmin=vmin,
        vmax=vmax,
    )

    plt.gca().set_xticks(
        [x + 0.5 for x in range(len(df.columns))]
    )  # Shift x-ticks to center of cells

    plt.gca().set_xticklabels(
        df.columns, rotation=x_tick_rotation, fontsize=x_tick_fontsize, ha="center"
    )

    plt.gca().set_yticks(
        [y + 0.5 for y in range(len(df.index))]
    )  # Shift y-ticks to center of cells
    plt.gca().set_yticklabels(
        df.index, rotation=y_tick_rotation, fontsize=y_tick_fontsize, va="center"
    )

    plt.gca().xaxis.set_label_position("top")
    plt.gca().xaxis.tick_top()

    if xlabel:
        plt.xlabel(xlabel, fontsize=xlabel_fontsize)

    if ylabel:
        plt.ylabel(ylabel, fontsize=ylabel_fontsize)

    if vert_lines is not None:
        if isinstance(vert_lines, int):
            vert_lines = list(range(0, df.shape[1], vert_lines))
        for pos in vert_lines:
            plt.axvline(pos, color=major_line_color, lw=2, ls=major_line_style)

    if horiz_lines is not None:
        if isinstance(horiz_lines, int):
            horiz_lines = list(range(0, df.shape[0], horiz_lines))
        for pos in horiz_lines:
            plt.axhline(pos, color=major_line_color, lw=2, ls=major_line_style)


def plot_simil_mat_with_labels(
    simil_mat,
    y,
    inner_class_ordering="mean_shift_clusters",
    brightness=1.0,
    figsize=(10, 10),
):
    """
    A function that plots similarity matrices, grouping labels together and sorting by descending sum of similarities
    within a group.
    """
    from sklearn.cluster import MeanShift

    simil_mat = simil_mat ** (1 / float(brightness))
    d = pd.DataFrame(simil_mat)
    d["y"] = y

    if inner_class_ordering == "sum_simil":
        d["order"] = d.sum(axis=1)
    elif inner_class_ordering == "mean_shift_clusters":
        d["order"] = np.nan
        for y_val in np.unique(y):
            lidx = y == y_val
            clus = MeanShift().fit(simil_mat[lidx][:, lidx])
            d["order"].iloc[lidx] = clus.labels_
    else:
        raise ValueError("Unknown inner_class_ordering")

    d = d.sort(["y", "order"], ascending=False)
    y_vals = d["y"]
    d = d.drop(labels=["y", "order"], axis=1)

    permi = d.index.values
    w = simil_mat[permi][:, permi]

    plt.figure(figsize=figsize)
    ax = plt.gca()
    ax.matshow(w, cmap="gray_r")
    ax.grid(b=False)
    ax.set_aspect("equal", "box")
    mids = list()
    unik_y_vals = np.unique(y_vals)
    for y_val in unik_y_vals:
        idx = np.where(y_vals == y_val)[0]
        pt = idx[0] - 0.5
        s = idx[-1] - idx[0] + 1
        mids.append(pt + s / 2)
        ax.add_patch(
            patches.Rectangle(
                xy=(pt, pt),
                width=s,
                height=s,
                fill=False,
                linewidth=2,
                color="blue",
                alpha=0.5,
            )
        )
    # plt.setp(ax.get_xticklabels(), visible=False);
    ax.xaxis.set_major_locator(plt.NullLocator())
    _ = ax.set_yticks(list(mids))
    _ = ax.set_yticklabels(unik_y_vals)
    _ = ax.set_xticks(list(mids))
    _ = ax.set_xticklabels(unik_y_vals, rotation=90)

    return y_vals.as_matrix()


def hierarchical_cluster_sorted_heatmap(
    df, only_return_sorted_df=False, seaborn_heatmap_kwargs=None
):
    """
    A function to plot a square df (i.e. same indices and columns) that contains distances/similarities as it's values,
    as a heatmap whose indices and columns are sorted according to a hierarchical clustering
    (based on the distances listed in the df).

    :param df: The distance (or similarity) square matrix
    :param only_return_sorted_df: Default False. Set to True to return the df instead of the heatmap
    :param seaborn_heatmap_kwargs: the arguments to use in seaborn.heatmap (default is dict(cbar=False))
    :return: whatever sns.heatmap returns, or the sorted df if only_return_sorted_df=True
    """
    import seaborn as sns
    import scipy.cluster.hierarchy as sch

    df = df.iloc[
        df.index.values, df.index.values
    ]  # to make sure df is an index aligned square df
    Y = sch.linkage(np.array(df), method="centroid")
    Z = sch.dendrogram(Y, orientation="right", no_plot=True)
    index = np.array(Z["leaves"])
    df = df.iloc[index, index]
    if only_return_sorted_df:
        return df
    else:
        if seaborn_heatmap_kwargs is None:
            seaborn_heatmap_kwargs = {}
        seaborn_heatmap_kwargs = dict({"cbar": False}, **seaborn_heatmap_kwargs)
        return sns.heatmap(df, **seaborn_heatmap_kwargs)
