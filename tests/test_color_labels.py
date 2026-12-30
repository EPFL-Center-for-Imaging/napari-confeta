import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib.pyplot as plt
import napari.layers
import numpy as np
import pandas as pd
import pytest

from napari_confeta._utils import color_labels_layer_by_values


@pytest.fixture
def layer():
    return napari.layers.Labels(np.array([[0, 1], [2, 3]]))


@pytest.fixture
def features():
    return pd.DataFrame({"label": [1, 2, 3], "area": [10, 20, 30]})


def test_colormap_spans_the_value_range(layer, features):
    color_labels_layer_by_values(
        layer, features, color_by="area", alpha_by=None, colormap="viridis"
    )

    viridis = plt.get_cmap("viridis")
    np.testing.assert_allclose(layer.get_color(1), viridis(0.0), atol=1e-6)
    np.testing.assert_allclose(layer.get_color(2), viridis(0.5), atol=1e-6)
    np.testing.assert_allclose(layer.get_color(3), viridis(1.0), atol=1e-6)


def test_opacity_increases_with_the_value_and_keeps_all_labels_visible(layer, features):
    color_labels_layer_by_values(
        layer, features, color_by="area", alpha_by="area", colormap="viridis"
    )

    alphas = [layer.get_color(label)[3] for label in (1, 2, 3)]
    np.testing.assert_allclose(alphas, [0.15, 0.575, 1])


def test_nan_values_are_transparent(layer, features):
    # Characterization test: labels without a value are not displayed
    features["area"] = [10, np.nan, 30]
    color_labels_layer_by_values(
        layer, features, color_by="area", alpha_by=None, colormap="viridis"
    )

    alphas = [layer.get_color(label)[3] for label in (1, 2, 3)]
    np.testing.assert_allclose(alphas, [1, 0, 1])


def test_random_colormap_gives_distinct_colors(layer, features):
    # Fails with NumPy 1.x if the code uses functions added in NumPy 2.0
    color_labels_layer_by_values(
        layer, features, color_by="area", alpha_by=None, colormap="random"
    )

    colors = {tuple(layer.get_color(label)) for label in (1, 2, 3)}
    assert len(colors) == 3
