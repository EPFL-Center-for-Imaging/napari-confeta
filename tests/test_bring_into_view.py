import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pytest

from napari_confeta import ConfigurableFeaturesTableWidget


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


def _volume():
    """Label 1 in slices 1-5 and label 2 in slices 30-33, in opposite corners."""
    lab = np.zeros((40, 200, 200), int)
    lab[1:6, 20:40, 20:40] = 1
    lab[30:34, 150:170, 160:180] = 2
    return lab


def _draw(viewer):
    """Update the visible area of the layers, as when the canvas is drawn."""
    viewer.window._qt_viewer.canvas.on_draw(None)


def _click(widget, label):
    labels = widget.selected_layer.features["label"].tolist()
    widget.table.setCurrentCell(labels.index(label), 0)
    widget._table_clicked()


def _view(viewer):
    return viewer.dims.point, viewer.camera.center, viewer.camera.zoom


def _label_at_center(viewer, layer):
    """Label displayed in the center of the canvas."""
    position = np.array(viewer.dims.point)
    position[list(viewer.dims.displayed)] = viewer.camera.center[-2:]
    return layer.get_value(position, world=True)


@pytest.mark.parametrize(
    "transform", [{}, {"scale": (2, 0.5, 0.5), "translate": (10, -30, 7)}]
)
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_click_moves_to_an_object_in_another_slice(viewer, transform, order):
    layer = viewer.add_labels(_volume(), **transform)
    widget = ConfigurableFeaturesTableWidget(viewer)
    viewer.dims.order = order
    viewer.dims.set_current_step(order[0], 3)
    viewer.camera.zoom = 5
    _draw(viewer)

    _click(widget, 2)
    assert layer.selected_label == 2
    assert _label_at_center(viewer, layer) == 2
    assert viewer.camera.zoom == 5


def test_click_moves_to_the_middle_slice(viewer):
    viewer.add_labels(_volume())
    widget = ConfigurableFeaturesTableWidget(viewer)
    viewer.dims.set_current_step(0, 3)
    _click(widget, 2)
    assert viewer.dims.current_step[0] == 32


def test_click_does_not_move_if_the_object_is_visible(viewer):
    viewer.add_labels(_volume())
    widget = ConfigurableFeaturesTableWidget(viewer)
    viewer.dims.set_current_step(0, 30)
    viewer.camera.zoom = 8
    viewer.camera.center = (0, 140, 150)  # Label 2 is only partly in the canvas
    _draw(viewer)

    view = _view(viewer)
    _click(widget, 2)
    assert _view(viewer) == view


@pytest.mark.parametrize("camera_center", [(0, 30, 30), (0, 5000, 5000)])
def test_click_centers_on_an_object_outside_of_the_canvas(viewer, camera_center):
    layer = viewer.add_labels(_volume())
    widget = ConfigurableFeaturesTableWidget(viewer)
    viewer.dims.set_current_step(0, 30)
    viewer.camera.zoom = 20
    viewer.camera.center = camera_center
    _draw(viewer)

    _click(widget, 2)
    assert viewer.dims.current_step[0] == 30  # The object is in this slice
    assert _label_at_center(viewer, layer) == 2
    assert viewer.camera.zoom == 20


def test_click_finds_an_object_on_the_edge_when_the_layer_is_out_of_the_canvas(viewer):
    lab = np.zeros((200, 200), int)
    lab[180:, 180:] = 1
    layer = viewer.add_labels(lab)
    widget = ConfigurableFeaturesTableWidget(viewer)
    viewer.camera.center = (0, 5000, 5000)
    _draw(viewer)

    _click(widget, 1)
    assert _label_at_center(viewer, layer) == 1


def test_click_finds_an_object_with_a_hole(viewer):
    ring = np.zeros((3, 100, 100), int)
    ring[2, 20:80, 20:80] = 1
    ring[2, 25:75, 25:75] = 0
    layer = viewer.add_labels(ring)
    widget = ConfigurableFeaturesTableWidget(viewer)
    viewer.dims.set_current_step(0, 0)
    _click(widget, 1)
    assert _label_at_center(viewer, layer) == 1


def test_click_keeps_the_time_point_if_the_object_is_present(viewer):
    movie = np.zeros((5, 10, 50, 50), int)
    movie[1:5, 7, 10:20, 10:20] = 1
    movie[4, 2, 30:40, 30:40] = 2
    layer = viewer.add_labels(movie)
    widget = ConfigurableFeaturesTableWidget(viewer)
    viewer.dims.set_current_step([0, 1], [1, 0])

    _click(widget, 1)
    assert viewer.dims.current_step[:2] == (1, 7)
    _click(widget, 2)
    assert viewer.dims.current_step[:2] == (4, 2)
    assert _label_at_center(viewer, layer) == 2


def test_click_with_a_layer_that_has_fewer_dimensions(viewer):
    viewer.add_image(np.zeros((5, 40, 200, 200)))
    layer = viewer.add_labels(_volume())
    widget = ConfigurableFeaturesTableWidget(viewer)
    viewer.dims.set_current_step([0, 1], [3, 3])

    _click(widget, 2)
    assert viewer.dims.current_step[:2] == (3, 32)
    assert _label_at_center(viewer, layer) == 2


def test_click_from_a_position_outside_of_the_layer(viewer):
    viewer.add_image(np.zeros((100, 200, 200)))
    layer = viewer.add_labels(_volume(), translate=(20, 0, 0))
    widget = ConfigurableFeaturesTableWidget(viewer)
    for step in (0, 99):
        viewer.dims.set_current_step(0, step)
        _click(widget, 2)
        assert viewer.dims.current_step[0] == 52
        assert _label_at_center(viewer, layer) == 2


def test_click_keeps_the_camera_in_3d(viewer):
    viewer.add_labels(_volume())
    widget = ConfigurableFeaturesTableWidget(viewer)
    viewer.dims.ndisplay = 3
    view = _view(viewer)
    _click(widget, 2)
    assert _view(viewer) == view


def test_click_on_an_erased_label_does_not_move(viewer):
    layer = viewer.add_labels(_volume())
    widget = ConfigurableFeaturesTableWidget(viewer)
    layer.data[layer.data == 2] = 0  # Emits no event, so the row is still listed
    view = _view(viewer)
    _click(widget, 2)
    assert _view(viewer) == view
