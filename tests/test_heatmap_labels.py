"""What ``heatmap`` writes on its axes, and which figure and axes it draws on."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from oplot import heatmap

DF = pd.DataFrame([[1, 2, 3], [4, 5, 6]], index=["x", "y"], columns=list("ABC"))


@pytest.fixture(autouse=True)
def _no_figures_left():
    plt.close("all")
    yield
    plt.close("all")


def _labels(ax):
    """The x and y tick labels, bottom and left ones only"""
    ax.figure.canvas.draw()
    return tuple(
        [tick.label1.get_text() for tick in axis.get_major_ticks()]
        for axis in (ax.xaxis, ax.yaxis)
    )


def test_a_dataframe_is_labeled_with_its_index_and_columns():
    heatmap(DF)
    assert _labels(plt.gca()) == (["A", "B", "C"], ["x", "y"])


def test_given_labels_win_over_those_of_the_dataframe():
    heatmap(DF, col_labels=["a", "b", "c"], y=[7, 8])
    assert _labels(plt.gca()) == (["a", "b", "c"], ["7", "8"])
    heatmap(DF, col_labels=False)
    assert _labels(plt.gca()) == ([], ["x", "y"])


def test_an_array_has_no_column_labels():
    heatmap(DF.to_numpy())
    assert _labels(plt.gca())[0] == []


@pytest.mark.parametrize("figsize", [None, (3, 3), False])
def test_everything_is_drawn_on_the_given_ax_and_no_figure_is_added(figsize):
    fig, (ax, other) = plt.subplots(1, 2)
    before = _labels(other)
    got = heatmap(DF, y=[1, 2], ax=ax, figsize=figsize, return_gcf=True)
    assert got is fig and plt.get_fignums() == [fig.number]
    assert _labels(ax) == (["A", "B", "C"], ["1", "2"])
    assert ax.collections and not other.collections and not other.images
    assert _labels(other) == before


def test_without_ax_a_figure_is_made_unless_figsize_is_false():
    heatmap(DF, figsize=(3, 4))
    assert tuple(plt.gcf().get_size_inches()) == (3, 4)
    heatmap(DF, figsize=False)
    assert len(plt.get_fignums()) == 1
    heatmap(DF)
    assert len(plt.get_fignums()) == 2


@pytest.mark.parametrize("shape", [(3000, 2), (2, 3000)])
def test_only_labels_that_fit_are_written(shape):
    heatmap(pd.DataFrame(np.zeros(shape)))
    many = max(_labels(plt.gca()), key=len)
    assert 20 < len(many) < 200
    step = int(many[1])
    assert many == [str(i * step) for i in range(len(many))]
