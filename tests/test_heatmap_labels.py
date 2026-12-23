"""What ``heatmap`` writes on its axes, and which figure and axes it draws on."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from oplot import heatmap
from oplot.matrix import labeled_heatmap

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
    assert 10 < len(many) < 200
    step = int(many[1])
    assert many == [str(i * step) for i in range(len(many))]


@pytest.mark.parametrize("columns", [40, 12])
def test_column_names_do_not_overlap(columns):
    names = [f"a_rather_long_name_{i}" for i in range(columns)]
    heatmap(pd.DataFrame(np.zeros((5, columns)), columns=names))
    ax = plt.gca()
    ax.figure.canvas.draw()
    boxes = [tick.label1.get_window_extent() for tick in ax.xaxis.get_major_ticks()]
    assert len(boxes) > 1
    assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))


def test_names_are_written_as_they_are():
    heatmap(pd.DataFrame([[1, 2]], columns=["a $x_$", "$b$"]))
    assert _labels(plt.gca())[0] == [r"a \$x_\$", r"\$b\$"]


@pytest.mark.parametrize("figsize", [None, False])
def test_pyplot_knows_the_image(figsize):
    heatmap(DF, figsize=figsize)
    image = plt.gca().images[0]
    assert plt.gci() is image
    plt.clim(0, 3)
    plt.colorbar()
    assert image.get_clim() == (0, 3)


def test_the_ax_may_be_in_a_subfigure():
    fig = plt.figure()
    ax = fig.subfigures(1, 2)[0].subplots()
    assert heatmap(DF, ax=ax, return_gcf=True) is fig
    assert _labels(ax) == (["A", "B", "C"], ["x", "y"])


def test_no_grid_is_drawn_however_often_it_is_called():
    ax = plt.figure().subplots()
    for _ in range(2):
        heatmap(DF, ax=ax)
        assert not any(line.get_visible() for line in ax.get_xgridlines())


def test_an_extent_is_filled_by_the_image():
    heatmap(DF, extent=(0, 1, 0, 1))
    assert (plt.xlim(), plt.ylim()) == ((0, 1), (0, 1))


def test_a_labeled_heatmap_has_no_grid():
    labeled_heatmap(DF.to_numpy(), y=np.array([0, 1]), col_labels=["A", "B", "C"])
    assert not any(line.get_visible() for line in plt.gca().get_xgridlines())
