import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pandas as pd
import pytest

from napari_confeta import ConfigurableFeaturesTableWidget, FeaturesColorWidget

MESSAGE = "Select a Labels layer to see its features."


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


@pytest.fixture
def labels_layer(viewer):
    return viewer.add_labels(np.array([[0, 1], [2, 3]]), name="cells")


def select_image(viewer):
    viewer.add_image(np.zeros((4, 4)))


def select_points(viewer):
    features = pd.DataFrame({"label": [1, 2], "quality": [0.1, 0.2]})
    viewer.add_points(np.zeros((2, 2)), features=features)


def select_several_layers(viewer):
    viewer.add_labels(np.array([[0, 1]]))
    viewer.layers.selection.update(viewer.layers)


def select_nothing(viewer):
    viewer.layers.selection.clear()


NOT_A_SINGLE_LABELS_LAYER = [
    select_image,
    select_points,
    select_several_layers,
    select_nothing,
]


@pytest.mark.parametrize("select", NOT_A_SINGLE_LABELS_LAYER)
def test_table_shows_a_message_without_a_labels_layer(viewer, labels_layer, select):
    widget = ConfigurableFeaturesTableWidget(viewer)
    controls = (widget.show_props_gb, widget.save_button)

    select(viewer)
    assert widget.status_label.text() == MESSAGE
    assert widget.table.isHidden()
    assert not any(control.isEnabled() for control in controls)

    viewer.layers.selection.active = labels_layer
    assert "cells" in widget.status_label.text()
    assert not widget.table.isHidden()
    assert widget.table.rowCount() == 4
    assert all(control.isEnabled() for control in controls)


@pytest.mark.parametrize("select", NOT_A_SINGLE_LABELS_LAYER)
def test_colors_show_a_message_without_a_labels_layer(viewer, labels_layer, select):
    widget = FeaturesColorWidget(viewer)
    controls = (widget.color_by_cb, widget.colormap_cb, widget.alpha_by_cb)

    select(viewer)
    assert widget.status_label.text() == MESSAGE
    assert not any(control.isEnabled() for control in controls)

    viewer.layers.selection.active = labels_layer
    assert "cells" in widget.status_label.text()
    assert all(control.isEnabled() for control in controls)


@pytest.mark.parametrize(
    "widget_class", [ConfigurableFeaturesTableWidget, FeaturesColorWidget]
)
def test_renaming_the_layer_updates_the_displayed_name(
    viewer, labels_layer, widget_class
):
    widget = widget_class(viewer)
    labels_layer.name = "nuclei"
    assert "nuclei" in widget.status_label.text()
