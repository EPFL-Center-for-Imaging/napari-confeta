import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib.pyplot as plt
import napari
import numpy as np
import pandas as pd
import pytest

from napari_confeta import FeaturesColorWidget


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


@pytest.fixture
def layers(viewer):
    lab = np.array([[0, 1], [2, 3]])
    # The area decreases with the label, so coloring by `label` or `area` gives different colors
    features = pd.DataFrame({"label": [1, 2, 3], "area": [30, 20, 10]})
    return [
        viewer.add_labels(lab.copy(), name=name, features=features.copy())
        for name in ("A", "B")
    ]


def test_choosing_a_feature_recolors_the_layer(viewer, layers):
    layer_a, _ = layers
    viewer.layers.selection.active = layer_a
    widget = FeaturesColorWidget(viewer)

    widget.color_by_cb.setCurrentText("area")

    viridis = plt.get_cmap("viridis")
    np.testing.assert_allclose(layer_a.get_color(1), viridis(1.0), atol=1e-6)
    np.testing.assert_allclose(layer_a.get_color(3), viridis(0.0), atol=1e-6)


def test_choices_are_restored_when_switching_layers(viewer, layers):
    layer_a, layer_b = layers
    viewer.layers.selection.active = layer_a
    widget = FeaturesColorWidget(viewer)
    widget.color_by_cb.setCurrentText("area")
    widget.alpha_by_cb.setCurrentText("area")
    widget.colormap_cb.setCurrentText("plasma")

    viewer.layers.selection.active = layer_b
    assert widget.color_by_cb.currentText() == ""
    assert widget.alpha_by_cb.currentText() == ""
    assert widget.colormap_cb.currentText() == "viridis"

    viewer.layers.selection.active = layer_a
    assert widget.color_by_cb.currentText() == "area"
    assert widget.alpha_by_cb.currentText() == "area"
    assert widget.colormap_cb.currentText() == "plasma"
    np.testing.assert_allclose(
        layer_a.get_color(1), plt.get_cmap("plasma")(1.0), atol=1e-6
    )


def test_colors_are_unchanged_until_a_feature_is_chosen(viewer, layers):
    layer_a, layer_b = layers
    colormaps = [layer.colormap for layer in layers]
    widget = FeaturesColorWidget(viewer)
    viewer.layers.selection.active = layer_a
    viewer.layers.selection.active = layer_b
    widget.colormap_cb.setCurrentText("plasma")
    widget.alpha_by_cb.setCurrentText("area")

    assert layer_a.colormap is colormaps[0]
    assert layer_b.colormap is colormaps[1]


def test_empty_choice_restores_the_previous_colors(viewer, layers):
    layer_a, layer_b = layers
    previous = napari.utils.DirectLabelColormap(color_dict={None: "black", 1: "red"})
    layer_a.colormap = previous
    viewer.layers.selection.active = layer_a
    widget = FeaturesColorWidget(viewer)
    widget.color_by_cb.setCurrentText("area")
    widget.colormap_cb.setCurrentText("plasma")
    viewer.layers.selection.active = layer_b
    viewer.layers.selection.active = layer_a
    assert layer_a.colormap is not previous

    widget.color_by_cb.setCurrentText("")
    assert layer_a.colormap is previous


def test_colormap_set_by_the_user_is_kept_when_switching_layers(viewer, layers):
    layer_a, layer_b = layers
    viewer.layers.selection.active = layer_a
    widget = FeaturesColorWidget(viewer)
    widget.color_by_cb.setCurrentText("area")

    user_colormap = napari.utils.colormaps.label_colormap(10)
    layer_a.colormap = user_colormap
    viewer.layers.selection.active = layer_b
    viewer.layers.selection.active = layer_a
    assert layer_a.colormap is user_colormap


def test_colors_follow_feature_changes(viewer, layers):
    layer_a, _ = layers
    viewer.layers.selection.active = layer_a
    widget = FeaturesColorWidget(viewer)
    widget.color_by_cb.setCurrentText("area")

    layer_a.features = pd.DataFrame({"label": [1, 2, 3], "area": [10, 20, 30]})

    np.testing.assert_allclose(
        layer_a.get_color(1), plt.get_cmap("viridis")(0.0), atol=1e-6
    )
