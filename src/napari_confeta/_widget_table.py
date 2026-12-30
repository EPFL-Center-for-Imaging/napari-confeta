from typing import Callable, Dict, List, Optional

import napari
import napari.layers
import numpy as np
import pandas as pd
from napari.utils.notifications import show_info
from napari_toolkit.containers.collapsible_groupbox import QCollapsibleGroupBox
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from napari_confeta._context import SelectionContext
from napari_confeta._events import default_table_click_event
from napari_confeta._featurizer import FeaturizerWidget
from napari_confeta._utils import displayed_features, layer_status_text


class TableUIStore:
    def __init__(self) -> None:
        """This object is used to keep track of the selected display parameters, for each layer."""
        # The `state` maps napari layers to selected UI values for these layers
        self.state: Dict[napari.layers.Layer, Dict] = {}

    def ensure_registered(self, layer: napari.layers.Layer) -> Dict:
        if layer in self.state:
            return self.state[layer]
        else:
            return self.register_new_layer(layer)

    def register_new_layer(self, layer: napari.layers.Layer) -> Dict:
        default_props = {
            "props_ui": {},
            "sort_by": "label",
            "ascending": True,
        }
        self.state[layer] = default_props
        return default_props

    def sorted_features_df(self, layer: napari.layers.Layer) -> pd.DataFrame:
        """Layer features sorted as displayed in the table (all columns kept)."""
        props = self.ensure_registered(layer)

        features_df = displayed_features(layer)

        sort_by = props["sort_by"]
        ascending = props["ascending"]
        if len(features_df.columns) > 0 and sort_by in features_df.columns:
            # Sort a copy (never reorder the layer's own features in place)
            try:
                features_df = features_df.sort_values(by=sort_by, ascending=ascending)
            except TypeError:
                # Mixed / non-comparable types (e.g. str and float): sort as text
                features_df = features_df.sort_values(
                    by=sort_by,
                    ascending=ascending,
                    key=lambda s: s.astype(str),
                )
        return features_df

    def layer_features_df(self, layer: napari.layers.Layer) -> pd.DataFrame:
        props = self.ensure_registered(layer)

        features_df = self.sorted_features_df(layer)

        if len(features_df.columns) > 0:
            # Filter columns to show
            props_ui = props["props_ui"]
            columns_to_show = []
            for k, v in props_ui.items():
                if (v.isChecked()) & (k in features_df.columns):
                    columns_to_show.append(k)

            return features_df[columns_to_show]
        else:
            return features_df

    def sort_by_column(self, layer: napari.layers.Layer, column: str) -> None:
        """Sort by a column (ascending), or reverse the order if the layer is already sorted by it."""
        props = self.ensure_registered(layer)
        props["ascending"] = props["sort_by"] != column or not props["ascending"]
        props["sort_by"] = column

    def get_prop_ui(self, layer: napari.layers.Layer, prop: str) -> Optional[QCheckBox]:
        props = self.ensure_registered(layer)
        return props["props_ui"].get(prop)

    def set_prop_ui(
        self, layer: napari.layers.Layer, prop: str, prop_checkbox: QCheckBox
    ):
        self.ensure_registered(layer)
        self.state[layer]["props_ui"][prop] = prop_checkbox


def _reset_table(table: QTableWidget) -> QTableWidget:
    """Utility function to reset a QTableWidget."""
    table.clear()
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setColumnCount(1)
    table.setRowCount(1)
    table.setVisible(False)
    return table


class ConfigurableFeaturesTableWidget(QWidget):
    def __init__(
        self,
        napari_viewer: napari.Viewer,
        table_click_callbacks: Optional[
            List[Callable[[SelectionContext], None]]
        ] = None,
        featurizer_functs: Optional[List[Callable[[np.ndarray], pd.DataFrame]]] = None,
    ):
        """
        Configurable features table widget for Napari.

        :param table_click_callabacks: A list of functions to call when a row in the table is clicked. Callback functions receive the selection context as input.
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
        self.props_ui_store = TableUIStore()

        # Keep track of the selected layer
        self.selected_layer = None

        ### Configurable table click events ###
        self.table_click_callbacks = [default_table_click_event]
        if table_click_callbacks is not None:
            self.table_click_callbacks.extend(table_click_callbacks)  # type: ignore

        # Create the layout
        self.setLayout(QGridLayout())
        self.layout().setAlignment(Qt.AlignmentFlag.AlignTop)

        # Displayed layer, or message if there is none
        self.status_label = QLabel()
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setWordWrap(True)
        self.layout().addWidget(self.status_label, 0, 0)  # type: ignore

        # Show properties
        self.show_props_gb = QCollapsibleGroupBox("Show properties")  # type: ignore
        self.show_props_gb.setChecked(False)
        self.sp_layout = QGridLayout(self.show_props_gb)
        self.layout().addWidget(self.show_props_gb, 1, 0)  # type: ignore

        # Table
        self.table = _reset_table(QTableWidget())
        self.table.clicked.connect(self._table_clicked)
        self.table.horizontalHeader().sectionClicked.connect(self._header_clicked)
        # TODO: Make the table expansible
        self.table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.layout().addWidget(self.table, 2, 0)  # type: ignore

        # Save as CSV button
        self.save_button = QPushButton("Save as CSV")
        self.save_button.clicked.connect(self._save_csv)
        self.layout().addWidget(self.save_button, 3, 0)  # type: ignore

        # Layer events
        self.viewer.layers.selection.events.changed.connect(
            self._layer_selection_changed
        )
        self.viewer.layers.events.inserted.connect(
            lambda e: self._layer_selection_changed(None)
        )
        self._layer_selection_changed(None)

    def _save_csv(self, e):
        layer = self.selected_layer
        if layer is not None:
            df = self.props_ui_store.layer_features_df(layer)
            if df is not None:
                filename, _ = QFileDialog.getSaveFileName(
                    self, "Save as CSV", ".", "*.csv"
                )
                if not filename:  # The dialog was cancelled
                    return
                df.to_csv(filename, index=False)
                show_info(f"Saved: {filename}")

    ### Callbacks that lead to updating the table UI (layer selection change, features change, selected label change) ###

    def _layer_selection_changed(self, event):
        if event is None:
            layer = self.viewer.layers.selection.active
        else:
            layer = event.source.active

        if isinstance(self.selected_layer, napari.layers.Labels):
            # Features changed or label changed *while the layer is selected* should update the UI
            self.selected_layer.events.features.disconnect(self._features_changed)
            self.selected_layer.events.selected_label.disconnect(
                self._selected_label_changed
            )
            self.selected_layer.events.name.disconnect(self._name_changed)

        if isinstance(layer, napari.layers.Labels):
            layer.events.features.connect(self._features_changed)
            layer.events.selected_label.connect(self._selected_label_changed)
            layer.events.name.connect(self._name_changed)

        self.selected_layer = layer

        self.update_ui(layer)

    def _name_changed(self, event):
        self.status_label.setText(layer_status_text(self.selected_layer))

    def _selected_label_changed(self, event):
        layer = event.sources[0]
        if not isinstance(layer, napari.layers.Labels):
            return
        self._update_table_layout(layer)

    def _features_changed(self, event):
        layer = event.sources[0]
        if not isinstance(layer, napari.layers.Labels):
            return
        self.update_ui(layer)

    ### UPDATE UI => Fills values for all display parameters + redraws the table ###

    def update_ui(self, layer: Optional[napari.layers.Layer]) -> None:
        is_labels = isinstance(layer, napari.layers.Labels)

        self.status_label.setText(layer_status_text(layer))
        for control in (self.show_props_gb, self.save_button):
            control.setEnabled(is_labels)

        if not is_labels:
            self._clear_visible_props_layout()
            self.table.setVisible(False)
            return

        # Update visible properties
        self._update_visible_props_layout(layer)

        # Sort and update table
        self._update_table_layout(layer)

    ### Events triggered by "update UI" ###

    def _clear_visible_props_layout(self):
        for i in reversed(range(self.sp_layout.count())):
            ui_item = self.sp_layout.itemAt(i)
            if ui_item is not None:
                ui_item_widget = ui_item.widget()
                if ui_item_widget is not None:
                    ui_item_widget.setParent(None)

    def _update_visible_props_layout(self, layer: napari.layers.Layer):
        self._clear_visible_props_layout()

        df_features = displayed_features(layer)

        # Populate the props layout
        if len(df_features.columns) > 0:
            for idx, prop in enumerate(df_features.columns):
                self.sp_layout.addWidget(QLabel(prop, self), idx, 0)

                prop_checkbox = self.props_ui_store.get_prop_ui(layer, prop)

                if prop_checkbox is None:
                    # Initialize a new checkbox component
                    prop_checkbox = QCheckBox()
                    prop_checkbox.setChecked(True)
                    prop_checkbox.toggled.connect(self._prop_checkbox_toggled)
                prop_checkbox.setVisible(True)

                self.sp_layout.addWidget(prop_checkbox, idx, 1)

                self.props_ui_store.set_prop_ui(layer, prop, prop_checkbox)

    ### Update table layout ###

    def _update_table_layout(self, layer: napari.layers.Layer):
        df_filtered = self.props_ui_store.layer_features_df(layer)

        n_rows = len(df_filtered)
        n_cols = len(df_filtered.columns)

        # Update the table UI
        self.table.setVisible(True)
        self.table.setRowCount(n_rows)
        self.table.setColumnCount(n_cols)
        for icol, col in enumerate(df_filtered.columns):
            self.table.setHorizontalHeaderItem(icol, QTableWidgetItem(col))

        self._update_sort_arrow(layer, list(df_filtered.columns))

        # Fill the Qtable with dataframe values
        for i, col in enumerate(df_filtered.columns):
            vals = df_filtered[col].values
            for k, val in enumerate(vals):
                self.table.setItem(k, i, QTableWidgetItem(str(val)))

        if isinstance(layer, napari.layers.Labels):
            if "label" in df_filtered.columns:
                selected_label = layer.selected_label
                self.table.clearSelection()  # The label may not be in the table
                # Select the table row if specified
                if selected_label is not None:
                    for k, val in enumerate(df_filtered["label"].values):
                        if val == selected_label:
                            self.table.selectRow(k)

    def _update_sort_arrow(self, layer: napari.layers.Layer, columns: List[str]):
        props = self.props_ui_store.ensure_registered(layer)
        header = self.table.horizontalHeader()
        is_shown = props["sort_by"] in columns  # The column may be hidden
        header.setSortIndicatorShown(is_shown)
        if is_shown:
            order = (
                Qt.SortOrder.AscendingOrder
                if props["ascending"]
                else Qt.SortOrder.DescendingOrder
            )
            header.setSortIndicator(columns.index(props["sort_by"]), order)

    ### Callbacks that trigger update table layout (sort changes, etc.) ###

    def _prop_checkbox_toggled(self):
        if not isinstance(self.selected_layer, napari.layers.Labels):
            return

        self._update_table_layout(self.selected_layer)

    def _header_clicked(self, col_idx: int):
        if not isinstance(self.selected_layer, napari.layers.Labels):
            return

        column = self.table.horizontalHeaderItem(col_idx).text()
        self.props_ui_store.sort_by_column(self.selected_layer, column)
        self.table.clearSelection()  # Clicking on a header selects the column
        self._update_table_layout(self.selected_layer)
        self.table.scrollToTop()

    ### Callback on table click (configurable) ###

    def _table_clicked(self):
        selected_table_idx = self.table.currentRow()

        if self.selected_layer is None:
            return

        # Same row order as the displayed table (sorted), so the clicked row index matches
        features_df = self.props_ui_store.sorted_features_df(self.selected_layer)

        if len(features_df) == 0:
            return

        selection_context = SelectionContext(
            viewer=self.viewer,
            selected_layer=self.selected_layer,
            selected_table_idx=selected_table_idx,
            features_table=features_df,
        )

        for func in self.table_click_callbacks:
            func(selection_context)
