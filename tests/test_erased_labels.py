import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pandas as pd
import pytest
from skimage.measure import regionprops_table

from napari_confeta import ConfigurableFeaturesTableWidget, FeaturesColorWidget
from napari_confeta._featurizer import Featurizer, FeaturizerWidget


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


def _area(labels):
    return pd.DataFrame(regionprops_table(labels, properties=["label", "area"]))


def _add_annotated_labels(viewer):
    """Labels 1, 2 and 3, each a 4x4 square with a `type` annotation."""
    lab = np.zeros((40, 40), int)
    lab[5:9, 5:9] = 1
    lab[20:24, 20:24] = 2
    lab[30:34, 5:9] = 3
    features = pd.DataFrame(
        {"label": [1, 2, 3], "type": ["neuron", "glia", "astrocyte"]}
    )
    return viewer.add_labels(lab, features=features)


def _paint(layer, position, label):
    """Paint a stroke and emit the `paint` event after it, as the brush does."""
    layer.brush_size = 12
    with layer.block_history():
        layer.paint(position, label)
    layer.events.paint(value=[])


def _types(layer):
    return layer.features.set_index("label")["type"].dropna().to_dict()


@pytest.mark.parametrize(
    "widget_classes",
    [
        [ConfigurableFeaturesTableWidget],
        [FeaturesColorWidget],
        [ConfigurableFeaturesTableWidget, FeaturesColorWidget],
    ],
)
@pytest.mark.parametrize("erased, position", [(2, (21, 21)), (3, (31, 6))])
def test_annotation_returns_after_undo(viewer, widget_classes, erased, position):
    layer = _add_annotated_labels(viewer)
    widgets = [cls(viewer) for cls in widget_classes]  # noqa: F841
    annotations = {1: "neuron", 2: "glia", 3: "astrocyte"}
    assert _types(layer) == annotations

    _paint(layer, position, 0)
    assert _types(layer) == {k: v for k, v in annotations.items() if k != erased}

    # Undo emits no event: the features are updated by the next edit
    layer.undo()
    _paint(layer, (5, 35), 1)
    assert _types(layer) == annotations


def test_annotation_survives_edits_while_erased(viewer):
    layer = _add_annotated_labels(viewer)
    widget = FeaturizerWidget(viewer)  # noqa: F841

    _paint(layer, (21, 21), 0)
    _paint(layer, (31, 6), 0)
    _paint(layer, (5, 35), 1)
    assert _types(layer) == {1: "neuron"}

    _paint(layer, (21, 21), 2)
    assert _types(layer) == {1: "neuron", 2: "glia"}
    _paint(layer, (31, 6), 3)
    assert _types(layer) == {1: "neuron", 2: "glia", 3: "astrocyte"}


def test_latest_annotation_is_restored(viewer):
    layer = _add_annotated_labels(viewer)
    widget = FeaturizerWidget(viewer)  # noqa: F841

    _paint(layer, (21, 21), 0)
    _paint(layer, (21, 21), 2)
    features = layer.features.copy()
    features.loc[features["label"] == 2, "type"] = "microglia"
    layer.features = features

    _paint(layer, (21, 21), 0)
    _paint(layer, (21, 21), 2)
    assert _types(layer)[2] == "microglia"


def test_featurizer_columns_are_recomputed_for_returning_labels(viewer):
    layer = _add_annotated_labels(viewer)
    widget = FeaturizerWidget(viewer, featurizer_functs=[_area])  # noqa: F841
    assert layer.features.set_index("label").loc[2, "area"] == 16

    _paint(layer, (21, 21), 0)
    _paint(layer, (21, 21), 2)

    features = layer.features.set_index("label")
    assert features.loc[2, "type"] == "glia"
    assert features.loc[2, "area"] == (layer.data == 2).sum() != 16


def test_removed_column_does_not_come_back(viewer):
    layer = _add_annotated_labels(viewer)
    featurizer = Featurizer()
    layer.data[20:24, 20:24] = 0
    featurizer.recompute_features(layer)

    layer.features = layer.features.drop(columns="type")
    layer.data[20:24, 20:24] = 2
    featurizer.recompute_features(layer)
    assert layer.features.columns.tolist() == ["label", "index"]


def test_erased_features_are_released_with_the_layer(viewer):
    layer = _add_annotated_labels(viewer)
    widget = FeaturizerWidget(viewer)
    _paint(layer, (21, 21), 0)
    assert layer in widget.featurizer_functs.erased_features

    viewer.layers.remove(layer)
    assert layer not in widget.featurizer_functs.erased_features
