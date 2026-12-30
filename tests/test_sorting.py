import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pandas as pd
import pytest
from qtpy.QtCore import Qt

from napari_confeta import ConfigurableFeaturesTableWidget

ASCENDING = Qt.SortOrder.AscendingOrder
DESCENDING = Qt.SortOrder.DescendingOrder


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


@pytest.fixture
def layers(viewer):
    lab = np.array([[0, 1], [2, 3]])
    features = pd.DataFrame({"label": [0, 1, 2, 3], "area": [0, 20, 100, 3]})
    return [
        viewer.add_labels(lab.copy(), name=name, features=features.copy())
        for name in ("A", "B")
    ]


def click_header(widget, column):
    widget.table.horizontalHeader().sectionClicked.emit(columns(widget).index(column))


def columns(widget):
    table = widget.table
    return [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]


def displayed_labels(widget):
    col_idx = columns(widget).index("label")
    table = widget.table
    return [int(table.item(i, col_idx).text()) for i in range(table.rowCount())]


def arrow(widget):
    header = widget.table.horizontalHeader()
    if not header.isSortIndicatorShown():
        return None
    return columns(widget)[header.sortIndicatorSection()], header.sortIndicatorOrder()


def test_table_opens_sorted_by_label(viewer, layers):
    widget = ConfigurableFeaturesTableWidget(viewer)
    assert displayed_labels(widget) == [0, 1, 2, 3]
    assert arrow(widget) == ("label", ASCENDING)


def test_clicking_a_header_sorts_then_reverses(viewer, layers):
    widget = ConfigurableFeaturesTableWidget(viewer)

    click_header(widget, "area")
    assert displayed_labels(widget) == [0, 3, 1, 2]
    assert arrow(widget) == ("area", ASCENDING)

    click_header(widget, "area")
    assert displayed_labels(widget) == [2, 1, 3, 0]
    assert arrow(widget) == ("area", DESCENDING)

    # Another column starts in ascending order again
    click_header(widget, "label")
    assert arrow(widget) == ("label", ASCENDING)


def test_sort_order_is_remembered_per_layer(viewer, layers):
    layer_a, layer_b = layers
    viewer.layers.selection.active = layer_a
    widget = ConfigurableFeaturesTableWidget(viewer)
    click_header(widget, "area")
    click_header(widget, "area")

    viewer.layers.selection.active = layer_b
    assert arrow(widget) == ("label", ASCENDING)

    viewer.layers.selection.active = layer_a
    assert arrow(widget) == ("area", DESCENDING)
    assert displayed_labels(widget) == [2, 1, 3, 0]


def test_no_arrow_when_the_sorted_column_is_hidden(viewer, layers):
    widget = ConfigurableFeaturesTableWidget(viewer)
    click_header(widget, "area")
    widget.props_ui_store.get_prop_ui(widget.selected_layer, "area").setChecked(False)

    assert arrow(widget) is None
    assert displayed_labels(widget) == [0, 3, 1, 2]
