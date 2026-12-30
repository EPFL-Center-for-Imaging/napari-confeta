from napari_confeta._context import SelectionContext
import napari
import napari.layers
import numpy as np


def _bring_label_into_view(
    viewer: napari.Viewer, layer: napari.layers.Labels, label: int
) -> None:
    """Move to a slice that contains the label and center the camera on it, unless part of it is already visible."""
    labels = layer.data
    if not isinstance(labels, np.ndarray):
        return

    # The layer axes are the last axes of the viewer
    offset = viewer.dims.ndim - layer.ndim
    displayed_axes = [ax - offset for ax in viewer.dims.displayed if ax >= offset]
    sliced_axes = [ax for ax in range(layer.ndim) if ax not in displayed_axes]

    position = np.round(layer.world_to_data(viewer.dims.point)).astype(int)

    # The current slice (cheap to look at), and the part of it shown in the canvas
    slice_idx = [slice(None)] * layer.ndim
    for ax in sliced_axes:
        # An empty range if the viewer is outside of the layer
        start = max(position[ax], 0)
        slice_idx[ax] = slice(start, max(position[ax] + 1, start))
    mask = labels[tuple(slice_idx)] == label

    if mask.any():
        if viewer.dims.ndisplay == 3:
            return  # The whole volume is displayed

        visible_idx = [slice(None)] * layer.ndim
        for ax in displayed_axes:
            low, high = layer.corner_pixels[:, ax]
            # Both corners are on the same edge if the layer is out of the canvas
            is_outside = low == high and labels.shape[ax] > 1
            visible_idx[ax] = slice(0) if is_outside else slice(low, high + 1)
        if mask[tuple(visible_idx)].any():
            return
    else:
        mask = labels == label
        if not mask.any():
            return  # The label was erased

        # Keep the position along the axes where the label is present, otherwise take its middle slice
        for ax in sliced_axes:
            other_axes = tuple(i for i in range(layer.ndim) if i != ax)
            present = np.flatnonzero(mask.any(axis=other_axes))
            if position[ax] not in present:
                position[ax] = present[len(present) // 2]
            mask = mask.take([position[ax]], axis=ax)

    # The pixel closest to the center, which is part of the label even if it has a hole
    coords = np.argwhere(mask)
    coords[:, sliced_axes] = position[sliced_axes]
    distances = np.linalg.norm(coords - coords.mean(axis=0), axis=1)
    center = layer.data_to_world(coords[distances.argmin()])

    viewer.dims.set_point(
        [ax + offset for ax in sliced_axes], [center[ax] for ax in sliced_axes]
    )

    if viewer.dims.ndisplay == 2:
        camera_center = list(viewer.camera.center)
        for i, ax in enumerate(viewer.dims.displayed):
            if ax >= offset:
                camera_center[i - 2] = center[ax - offset]
        viewer.camera.center = tuple(camera_center)


def default_table_click_event(ctx: SelectionContext) -> None:
    """Default table click event. Selects the label from the selected table row in the labels layer, and brings it into view if it is not visible."""
    if ctx.features_table is None:
        return

    if not isinstance(ctx.selected_layer, napari.layers.Labels):
        return

    selected_table_label = ctx.features_table["label"].values[ctx.selected_table_idx]
    ctx.selected_layer.selected_label = selected_table_label

    _bring_label_into_view(ctx.viewer, ctx.selected_layer, selected_table_label)
