import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib.pyplot as plt
import napari
import numpy as np
import pandas as pd
import pytest

from napari_confeta import FeaturesColorWidget
from napari_confeta._utils import format_value


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


@pytest.fixture
def layer(viewer):
    features = pd.DataFrame(
        {
            "label": [1, 2, 3],
            "area": [66, 500, 1010],
            "score": [0.25, 0.5, np.nan],
            "same": [7, 7, 7],
            "empty": [np.nan] * 3,
        }
    )
    return viewer.add_labels(np.array([[0, 1], [2, 3]]), features=features)


@pytest.fixture
def widget(viewer, layer):
    return FeaturesColorWidget(viewer)


def _range(widget):
    """Values shown next to the color bar, or None if it is hidden."""
    bar = widget.color_bar
    if bar.isHidden():
        return None
    return bar.low_label.text(), bar.high_label.text()


def _end_colors(widget, width=300):
    """Colors drawn at both ends of the bar."""
    widget.color_bar.resize(width, 20)
    bar = widget.color_bar.bar
    image = bar.grab().toImage()
    ends = (image.pixelColor(x, image.height() // 2) for x in (1, image.width() - 2))
    return [(c.redF(), c.greenF(), c.blueF()) for c in ends]


def test_bar_is_shown_once_a_feature_is_chosen(widget):
    assert _range(widget) is None
    widget.color_by_cb.setCurrentText("area")
    assert _range(widget) == ("66", "1010")
    widget.color_by_cb.setCurrentText("")
    assert _range(widget) is None


@pytest.mark.parametrize("width", [150, 300, 1000])
@pytest.mark.parametrize("colormap", ["viridis", "Reds"])
def test_bar_has_the_colors_of_the_lowest_and_highest_objects(
    widget, layer, colormap, width
):
    widget.color_by_cb.setCurrentText("area")
    widget.colormap_cb.setCurrentText(colormap)
    low, high = _end_colors(widget, width)
    np.testing.assert_allclose(low, layer.get_color(1)[:3], atol=0.05)
    np.testing.assert_allclose(high, layer.get_color(3)[:3], atol=0.05)


def test_bar_is_hidden_for_the_random_colormap(widget):
    widget.color_by_cb.setCurrentText("area")
    widget.colormap_cb.setCurrentText("random")
    assert _range(widget) is None
    widget.colormap_cb.setCurrentText("plasma")
    assert _range(widget) == ("66", "1010")


def test_bar_follows_the_selected_layer(viewer, layer, widget):
    widget.color_by_cb.setCurrentText("area")
    other = viewer.add_labels(layer.data.copy())
    assert _range(widget) is None
    widget.color_by_cb.setCurrentText("label")
    assert _range(widget) == ("1", "3")

    viewer.layers.selection.active = layer
    assert _range(widget) == ("66", "1010")
    viewer.layers.selection.update([layer, other])
    assert _range(widget) is None


def test_bar_follows_feature_changes(layer, widget):
    widget.color_by_cb.setCurrentText("area")
    layer.features = layer.features.assign(area=[5, 6, 7])
    assert _range(widget) == ("5", "7")


def test_bar_is_hidden_when_the_user_sets_another_colormap(layer, widget):
    widget.color_by_cb.setCurrentText("area")
    layer.colormap = napari.utils.colormaps.label_colormap(10)
    assert _range(widget) is None


def test_range_covers_the_colored_objects_only(widget):
    # Label 3 has no score, so it is not displayed
    widget.color_by_cb.setCurrentText("area")
    widget.alpha_by_cb.setCurrentText("score")
    assert _range(widget) == ("66", "500")


def test_bar_has_a_single_color_when_all_values_are_equal(widget, layer):
    widget.color_by_cb.setCurrentText("same")
    assert _range(widget) == ("7", "7")
    low, high = _end_colors(widget)
    assert low == high
    np.testing.assert_allclose(low, plt.get_cmap("viridis")(1.0)[:3], atol=0.01)


def test_bar_is_hidden_for_a_feature_without_values(widget):
    widget.color_by_cb.setCurrentText("area")
    widget.color_by_cb.setCurrentText("empty")
    assert _range(widget) is None


@pytest.mark.parametrize(
    "value, text",
    [
        (0, "0"),
        (-3, "-3"),
        (0.123456, "0.1235"),
        (12345.6, "12346"),
        (0.0000012, "1.2e-06"),
        (2.5e9, "2.5e+09"),
    ],
)
def test_values_are_shortened(value, text):
    assert format_value(value) == text
