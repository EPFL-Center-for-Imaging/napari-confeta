import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QFileDialog
from skimage.measure import regionprops_table

from napari_confeta import ConfigurableFeaturesTableWidget, FeaturesColorWidget
from napari_confeta._featurizer import Featurizer


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


@pytest.fixture
def layer(viewer):
    """Two objects, labeled 300 (area 16) and 5100 (area 36)."""
    lab = np.zeros((60, 60), int)
    lab[5:9, 5:9] = 300
    lab[20:26, 20:26] = 5100
    features = pd.DataFrame({"label": [300, 5100], "type": ["a", "b"]})
    return viewer.add_labels(lab, features=features)


def _area(labels):
    return pd.DataFrame(regionprops_table(labels, properties=["label", "area"])).astype(
        int
    )


def _score_of_first_two(labels):
    return pd.DataFrame({"label": [1, 2], "score": [0.1, 0.2]})


def _displayed_columns(widget):
    table = widget.table
    return [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]


def test_table_and_csv_have_one_row_per_object(viewer, layer, monkeypatch, tmp_path):
    widget = ConfigurableFeaturesTableWidget(viewer, featurizer_functs=[_area])
    assert widget.table.rowCount() == 2
    assert _displayed_columns(widget) == ["label", "type", "area"]

    path = tmp_path / "features.csv"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *args: (str(path), "*.csv")
    )
    widget._save_csv(None)
    assert path.read_text().splitlines() == ["label,type,area", "300,a,16", "5100,b,36"]


def test_hovering_shows_the_features_of_the_label(viewer, layer):
    Featurizer([_area]).recompute_features(layer)

    hovered = layer.get_status((22, 22), world=True)["coordinates"]
    assert "label: 5100" in hovered
    assert "area: 36" in hovered
    assert "type: b" in hovered


def test_index_column_is_not_offered_for_coloring(viewer, layer):
    widget = FeaturesColorWidget(viewer, featurizer_functs=[_area])
    for dropdown in (widget.color_by_cb, widget.alpha_by_cb):
        items = [dropdown.itemText(i) for i in range(dropdown.count())]
        assert items == ["", "label", "area"]


def test_row_is_deselected_when_the_picked_label_is_not_listed(viewer, layer):
    widget = ConfigurableFeaturesTableWidget(viewer)
    layer.selected_label = 5100
    assert [i.row() for i in widget.table.selectionModel().selectedRows()] == [1]

    layer.selected_label = 7
    assert widget.table.selectionModel().selectedRows() == []


@pytest.mark.parametrize(
    "featurizers", [[_area, _score_of_first_two], [_score_of_first_two, _area]]
)
def test_partial_featurizer_keeps_all_labels(featurizers):
    lab = np.zeros((20, 20), int)
    lab[0:2, 0:2] = 1
    lab[5:8, 5:8] = 2
    lab[10:15, 10:15] = 3
    layer = napari.layers.Labels(
        lab, features=pd.DataFrame({"label": [1, 2, 3], "type": list("abc")})
    )
    featurizer = Featurizer(featurizers)
    for _ in range(2):  # Recomputing gives the same result
        featurizer.recompute_features(layer)
        features = layer.features
        assert features["label"].tolist() == [1, 2, 3]
        assert features["type"].tolist() == ["a", "b", "c"]
        assert features["area"].tolist() == [4, 9, 25]
        np.testing.assert_equal(features["score"].tolist(), [0.1, 0.2, np.nan])


def test_shared_column_is_replaced_by_the_featurizer():
    lab = np.array([[0, 1, 1], [2, 2, 2]])
    layer = napari.layers.Labels(
        lab, features=pd.DataFrame({"label": [1, 2], "area": [-1, -1]})
    )
    Featurizer([_area]).recompute_features(layer)
    assert layer.features["area"].tolist() == [2, 3]
