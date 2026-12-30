from typing import Callable, Dict, List, Optional

import matplotlib.pyplot as plt
import napari
import napari.layers
import numpy as np
import pandas as pd
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage, QPixmap
from qtpy.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QLabel, QWidget

from napari_confeta._featurizer import FeaturizerWidget
from napari_confeta._utils import (
    color_labels_layer_by_values,
    displayed_features,
    drop_uncolored_rows,
    format_value,
    layer_status_text,
    numeric_columns,
)

# Selected colormaps from Matplotlib (https://matplotlib.org/stable/users/explain/colors/colormaps.html)
# We avoid colormaps with black values as they get rendered weirdly.
COLORMAPS = [
    "viridis",
    "plasma",
    "cividis",
    "coolwarm",
    "jet",
    "Reds",
    "Greens",
    "Blues",
    "random",  # Specially handled (not a matplotlib colormap)
]


class ColorUIStore:
    def __init__(self) -> None:
        """This object is used to keep track of the selected display parameters, for each layer."""
        self.state: Dict[napari.layers.Layer, Dict] = {}

    def ensure_registered(self, layer: napari.layers.Layer) -> Dict:
        if layer in self.state:
            return self.state[layer]
        else:
            return self.register_new_layer(layer)

    def register_new_layer(self, layer: napari.layers.Layer) -> Dict:
        default_props = {
            "color_by": "",
            "alpha_by": "",
            "colormap": COLORMAPS[0],
            "previous_colormap": None,  # Layer colormap before it was colored
            "applied_colormap": None,  # Layer colormap set by this widget
        }
        self.state[layer] = default_props
        return default_props

    def get_color_by(self, layer: napari.layers.Layer) -> Optional[str]:
        props = self.ensure_registered(layer)
        return props.get("color_by")

    def set_color_by(self, layer: napari.layers.Layer, color_by: str):
        self.ensure_registered(layer)
        self.state[layer]["color_by"] = color_by

    def get_alpha_by(self, layer: napari.layers.Layer) -> Optional[str]:
        props = self.ensure_registered(layer)
        return props.get("alpha_by")

    def set_alpha_by(self, layer: napari.layers.Layer, alpha_by: str):
        self.ensure_registered(layer)
        self.state[layer]["alpha_by"] = alpha_by

    def get_colormap(self, layer: napari.layers.Layer) -> Optional[str]:
        props = self.ensure_registered(layer)
        return props.get("colormap")

    def set_colormap(self, layer: napari.layers.Layer, colormap: str):
        self.ensure_registered(layer)
        self.state[layer]["colormap"] = colormap

    def owns_colormap(self, layer: napari.layers.Labels) -> bool:
        """Whether the current colormap of the layer was set by this widget."""
        return layer.colormap is self.ensure_registered(layer)["applied_colormap"]

    def get_color_by_col_idx(self, layer: napari.layers.Layer) -> Optional[int]:
        features_df = displayed_features(layer)
        color_by = self.get_color_by(layer)
        cols = numeric_columns(features_df)
        if color_by in cols:
            for col_idx, col in enumerate(cols):
                if col == color_by:
                    return col_idx

    def get_alpha_by_col_idx(self, layer: napari.layers.Layer) -> Optional[int]:
        features_df = displayed_features(layer)
        alpha_by = self.get_alpha_by(layer)
        cols = numeric_columns(features_df)
        if alpha_by in cols:
            for col_idx, col in enumerate(cols):
                if col == alpha_by:
                    return col_idx

    def get_colormap_col_idx(self, layer: napari.layers.Layer) -> Optional[int]:
        colormap = self.get_colormap(layer)
        for col_idx, col in enumerate(COLORMAPS):
            if col == colormap:
                return col_idx


class ColorBar(QWidget):
    BAR_HEIGHT = 12

    def __init__(self) -> None:
        """Horizontal color bar, with the lowest and highest values on its sides."""
        super().__init__()
        self.low_label = QLabel()
        self.high_label = QLabel()

        self.bar = QLabel()
        self.bar.setFixedHeight(self.BAR_HEIGHT)
        self.bar.setMinimumWidth(40)
        self.bar.setScaledContents(True)

        self.setLayout(QHBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.layout().addWidget(self.low_label)
        self.layout().addWidget(self.bar, 1)  # type: ignore
        self.layout().addWidget(self.high_label)

    def set_range(self, colormap: str, low: float, high: float) -> None:
        self.low_label.setText(format_value(low))
        self.high_label.setText(format_value(high))

        # If all values are equal, they have the last color of the colormap
        positions = np.linspace(0 if low < high else 1, 1, 256)
        rgba = plt.get_cmap(colormap)(positions, bytes=True)
        # As many rows as in the widget, because Qt does not draw an image that is too thin
        rgba = np.tile(rgba, (self.BAR_HEIGHT, 1, 1))
        image = QImage(
            rgba.tobytes(),
            256,
            self.BAR_HEIGHT,
            4 * 256,
            QImage.Format.Format_RGBA8888,
        )
        self.bar.setPixmap(QPixmap.fromImage(image))


class FeaturesColorWidget(QWidget):
    def __init__(
        self,
        napari_viewer: napari.Viewer,
        featurizer_functs: Optional[List[Callable[[np.ndarray], pd.DataFrame]]] = None,
    ):
        """
        Configurable features color widget for Napari.

        :param featurizer_functs: A list of functions that compute features on Labels layers. Called the first time a Labels layer is selected, and when the labels data changes.
        """
        super().__init__()
        self.viewer = napari_viewer

        # The "Featurizer widget" has no layout of itself, but it connects viewer events and manages recomputing features.
        featurizer_widget = FeaturizerWidget(
            napari_viewer=napari_viewer,
            featurizer_functs=featurizer_functs,
        )

        # The "Props UI store" stores and allows to retreive display choices for all napari layers
        self.props_ui_store = ColorUIStore()

        # Keep track of the selected layer
        self.selected_layer = None

        # Create the layout
        self.setLayout(QGridLayout())
        self.layout().setAlignment(Qt.AlignmentFlag.AlignTop)

        # Displayed layer, or message if there is none
        self.status_label = QLabel()
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setWordWrap(True)
        self.layout().addWidget(self.status_label, 0, 0, 1, 2)  # type: ignore

        # `Color by` = Hue of the selected labels layer
        self.layout().addWidget(QLabel("Color by", self), 1, 0)  # type: ignore
        self.color_by_cb = QComboBox()
        self.color_by_cb.addItems([""])
        self.layout().addWidget(self.color_by_cb, 1, 1)  # type: ignore
        self.color_by_cb.currentTextChanged.connect(self._color_changed)

        # Colormap selection
        self.layout().addWidget(QLabel("Colormap", self), 2, 0)  # type: ignore
        self.colormap_cb = QComboBox()
        self.colormap_cb.addItems(COLORMAPS)
        self.layout().addWidget(self.colormap_cb, 2, 1)  # type: ignore
        self.colormap_cb.currentTextChanged.connect(self._colormap_changed)

        # Alpha (opacity)
        self.layout().addWidget(QLabel("Opacity", self), 3, 0)  # type: ignore
        self.alpha_by_cb = QComboBox()
        self.alpha_by_cb.addItems([""])
        self.layout().addWidget(self.alpha_by_cb, 3, 1)  # type: ignore
        self.alpha_by_cb.currentTextChanged.connect(self._alpha_changed)

        # Value range of the colors
        self.color_bar = ColorBar()
        self.layout().addWidget(self.color_bar, 4, 0, 1, 2)  # type: ignore

        # Layer events
        self.viewer.layers.selection.events.changed.connect(
            self._layer_selection_changed
        )
        self.viewer.layers.events.inserted.connect(
            lambda e: self._layer_selection_changed(None)
        )
        self._layer_selection_changed(None)

    ### Callbacks that lead to updating the UI (layer selection change, features change, selected label change) ###

    def _layer_selection_changed(self, event):
        if event is None:
            layer = self.viewer.layers.selection.active
        else:
            layer = event.source.active

        if isinstance(self.selected_layer, napari.layers.Labels):
            self.selected_layer.events.features.disconnect(self._features_changed)
            self.selected_layer.events.name.disconnect(self._name_changed)
            self.selected_layer.events.colormap.disconnect(self._layer_colormap_changed)

        if isinstance(layer, napari.layers.Labels):
            layer.events.features.connect(self._features_changed)
            layer.events.name.connect(self._name_changed)
            layer.events.colormap.connect(self._layer_colormap_changed)

        self.selected_layer = layer

        self.update_ui(layer)

    def _name_changed(self, event):
        self.status_label.setText(layer_status_text(self.selected_layer))

    def _layer_colormap_changed(self, event):
        self._update_color_bar(self.selected_layer)

    def _features_changed(self, event):
        layer = event.sources[0]
        if not isinstance(layer, napari.layers.Labels):
            return
        self.update_ui(layer)

        # Update the colors, unless the user has set another colormap in the meantime
        if self.props_ui_store.owns_colormap(layer):
            self._update_layer_colors(layer)

    ### UPDATE UI => Fills values for all display parameter comboboxes, etc. + redraws the UI ###

    def update_ui(self, layer: Optional[napari.layers.Layer]) -> None:
        is_labels = isinstance(layer, napari.layers.Labels)
        dropdowns = (self.color_by_cb, self.alpha_by_cb, self.colormap_cb)

        self.status_label.setText(layer_status_text(layer))
        for dropdown in dropdowns:
            dropdown.setEnabled(is_labels)

        self._update_color_bar(layer)

        if not is_labels:
            return

        # Updating the dropdowns should not change the layer colors
        for dropdown in dropdowns:
            dropdown.blockSignals(True)

        # Update color dropdown
        self._update_color_cb(layer)

        # Update alpha dropdown
        self._update_alpha_cb(layer)

        # Update colormap dropdown
        self._update_colormap_cb(layer)

        for dropdown in dropdowns:
            dropdown.blockSignals(False)

    ### Events triggered by "update UI" ###

    def _update_color_cb(self, layer: napari.layers.Layer):
        col_idx = self.props_ui_store.get_color_by_col_idx(layer)

        self.color_by_cb.clear()
        self.color_by_cb.addItems([""])

        df_features = displayed_features(layer)

        self.color_by_cb.addItems(numeric_columns(df_features))

        if col_idx is not None:
            col_idx = col_idx + 1  # offset due to the extra "" item
            self.color_by_cb.setCurrentIndex(col_idx)
        else:
            self.props_ui_store.set_color_by(layer, "")

    def _update_alpha_cb(self, layer: napari.layers.Layer):
        col_idx = self.props_ui_store.get_alpha_by_col_idx(layer)

        self.alpha_by_cb.clear()
        self.alpha_by_cb.addItems([""])

        df_features = displayed_features(layer)

        self.alpha_by_cb.addItems(numeric_columns(df_features))

        if col_idx is not None:
            col_idx = col_idx + 1  # offset due to the extra "" item
            self.alpha_by_cb.setCurrentIndex(col_idx)
        else:
            self.props_ui_store.set_alpha_by(layer, "")

    def _update_colormap_cb(self, layer: napari.layers.Layer):
        colormap_idx = self.props_ui_store.get_colormap_col_idx(layer)
        if colormap_idx is not None:
            self.colormap_cb.setCurrentIndex(colormap_idx)

    def _update_color_bar(self, layer: napari.layers.Layer | None) -> None:
        """Show the range of the selected feature, if the layer is colored by it."""
        self.color_bar.setVisible(False)

        if not isinstance(layer, napari.layers.Labels):
            return

        props = self.props_ui_store.ensure_registered(layer)
        features_df = displayed_features(layer)
        if (
            not self.props_ui_store.owns_colormap(layer)
            or props["colormap"] == "random"  # The colors have no order
            or props["color_by"] not in numeric_columns(features_df)
        ):
            return

        values = drop_uncolored_rows(features_df, props["color_by"], props["alpha_by"])[
            props["color_by"]
        ]
        if len(values) == 0:
            return

        self.color_bar.set_range(props["colormap"], values.min(), values.max())
        self.color_bar.setVisible(True)

    ### Callbacks that trigger a color change in the Labels layer ###

    def _color_changed(self):
        if not isinstance(self.selected_layer, napari.layers.Labels):
            return

        self.props_ui_store.set_color_by(
            self.selected_layer, self.color_by_cb.currentText()
        )
        self._update_layer_colors(self.selected_layer)

    def _colormap_changed(self):
        if not isinstance(self.selected_layer, napari.layers.Labels):
            return

        self.props_ui_store.set_colormap(
            self.selected_layer, self.colormap_cb.currentText()
        )
        self._update_layer_colors(self.selected_layer)

    def _alpha_changed(self):
        if not isinstance(self.selected_layer, napari.layers.Labels):
            return

        self.props_ui_store.set_alpha_by(
            self.selected_layer, self.alpha_by_cb.currentText()
        )
        self._update_layer_colors(self.selected_layer)

    def _update_layer_colors(self, layer: napari.layers.Labels) -> None:
        """Color the layer by the selected feature, or restore its previous colormap if no feature is selected."""
        props = self.props_ui_store.ensure_registered(layer)
        owns_colormap = self.props_ui_store.owns_colormap(layer)

        if props["color_by"] == "":
            if owns_colormap:
                layer.colormap = props["previous_colormap"]
            return

        colormap_before = layer.colormap
        color_labels_layer_by_values(
            layer,
            layer.features,
            color_by=props["color_by"],
            alpha_by=props["alpha_by"],
            colormap=props["colormap"],
        )
        if layer.colormap is not colormap_before:  # Otherwise, there was nothing to color
            if not owns_colormap:
                props["previous_colormap"] = colormap_before
            props["applied_colormap"] = layer.colormap

        self._update_color_bar(layer)
