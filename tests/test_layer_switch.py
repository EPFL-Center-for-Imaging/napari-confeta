import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pandas as pd
import pytest

from napari_confeta import ConfigurableFeaturesTableWidget, FeaturesColorWidget


class AreaFeaturizer:
    """Computes the area of each label and counts its calls."""

    def __init__(self, column="area"):
        self.column = column
        self.n_calls = 0

    def __call__(self, labels):
        self.n_calls += 1
        label, area = np.unique(labels[labels > 0], return_counts=True)
        return pd.DataFrame({"label": label, self.column: area})


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


@pytest.fixture
def layers(viewer):
    """Two layers with labels 1 (area 4) and 2 (area 9). The first one is selected."""
    lab = np.zeros((20, 20), int)
    lab[0:2, 0:2] = 1
    lab[5:8, 5:8] = 2
    added = [viewer.add_labels(lab.copy(), name=name) for name in ("a", "b")]
    viewer.layers.selection.active = added[0]
    return added


def _visit(viewer, *layers):
    for layer in layers:
        viewer.layers.selection.active = layer


def _areas(layer):
    return dict(zip(layer.features["label"], layer.features["area"]))


def test_featurizer_runs_once_per_layer_without_edits(viewer, layers):
    a, b = layers
    area = AreaFeaturizer()
    widget = ConfigurableFeaturesTableWidget(viewer, featurizer_functs=[area])
    _visit(viewer, b, a, b, a, b)
    assert area.n_calls == 2
    assert _areas(a) == _areas(b) == {1: 4, 2: 9}
    assert widget.table.rowCount() == 2


def test_two_widgets_do_not_trigger_each_other(viewer, layers):
    a, b = layers
    area, size = AreaFeaturizer(), AreaFeaturizer("size")
    widgets = [  # noqa: F841
        ConfigurableFeaturesTableWidget(viewer, featurizer_functs=[area]),
        FeaturesColorWidget(viewer, featurizer_functs=[size]),
    ]
    _visit(viewer, b, a, b, a, b)
    assert (area.n_calls, size.n_calls) == (2, 2)
    assert a.features["size"].tolist() == a.features["area"].tolist() == [4, 9]


def test_painting_on_the_selected_layer_updates_its_features(viewer, layers):
    a, _ = layers
    widget = ConfigurableFeaturesTableWidget(  # noqa: F841
        viewer, featurizer_functs=[AreaFeaturizer()]
    )
    a.brush_size = 1
    with a.block_history():  # The brush emits `paint` after the stroke
        a.paint((15, 15), 3)
    a.events.paint(value=[])
    assert _areas(a) == {1: 4, 2: 9, 3: 1}


def _assign_data(layer):
    data = layer.data.copy()
    data[15, 15] = 3
    layer.data = data


def _edit_in_place(layer):
    layer.data[15, 15] = 3  # Emits no event


def _fill_background(layer):
    layer.data[15, 15] = 7
    layer.fill((15, 15), 3)  # Emits `paint` before the data changes


@pytest.mark.parametrize("edit", [_assign_data, _edit_in_place, _fill_background])
@pytest.mark.parametrize("is_selected", [True, False])
def test_edited_layer_is_up_to_date_when_selected_again(
    viewer, layers, edit, is_selected
):
    a, b = layers
    widget = ConfigurableFeaturesTableWidget(  # noqa: F841
        viewer, featurizer_functs=[AreaFeaturizer()]
    )
    if not is_selected:
        _visit(viewer, b)
    edit(a)
    _visit(viewer, b, a)
    assert _areas(a) == {1: 4, 2: 9, 3: 1}


def test_undo_is_taken_into_account_when_selected_again(viewer, layers):
    a, b = layers
    widget = ConfigurableFeaturesTableWidget(  # noqa: F841
        viewer, featurizer_functs=[AreaFeaturizer()]
    )
    a.fill((6, 6), 0)
    _visit(viewer, b, a)
    assert _areas(a) == {1: 4}

    a.undo()
    _visit(viewer, b, a)
    assert _areas(a) == {1: 4, 2: 9}


def test_replaced_features_are_completed_when_selected_again(viewer, layers):
    a, b = layers
    widget = ConfigurableFeaturesTableWidget(  # noqa: F841
        viewer, featurizer_functs=[AreaFeaturizer()]
    )
    _visit(viewer, b)
    a.features = pd.DataFrame({"label": [1, 2], "type": ["neuron", "glia"]})
    _visit(viewer, a)
    assert _areas(a) == {1: 4, 2: 9}
    assert a.features["type"].tolist() == ["neuron", "glia"]


def test_annotations_are_kept_without_recomputing(viewer, layers):
    a, b = layers
    area = AreaFeaturizer()
    widget = ConfigurableFeaturesTableWidget(  # noqa: F841
        viewer, featurizer_functs=[area]
    )
    a.features = a.features.assign(type=["neuron", "glia"])
    _visit(viewer, b, a)
    assert area.n_calls == 2
    assert a.features["type"].tolist() == ["neuron", "glia"]
