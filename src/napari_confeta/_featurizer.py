import zlib
from typing import Callable, List, Optional

import napari.layers
import numpy as np
import pandas as pd
from napari.utils.notifications import show_warning

from napari_confeta._utils import sanitize_layer_features

from numba import njit


@njit
def _fast_counts(mask: np.ndarray):
    """Numba-ized algorithm to find the unique values in a 3D mask."""
    flat_mask = mask.ravel()
    val_set = np.arange(flat_mask.max() + 1)
    present = np.zeros(len(val_set), dtype=np.bool_)
    for val in flat_mask:
        if not present[val]:
            present[val] = True
    return present, val_set


def fast_uniques(mask_tyx: np.ndarray) -> np.ndarray:
    counts, val_set = _fast_counts(mask_tyx)
    return val_set[counts]


def labels_checksum(labels: np.ndarray) -> tuple:
    """Changes when the labels change. Napari emits no event for some edits (undo, changes in place)."""
    return labels.shape, labels.dtype, zlib.crc32(np.ascontiguousarray(labels))


def default_featurizer(labels: np.ndarray) -> pd.DataFrame:
    """One row per object in the image (the background is not an object)."""
    present_labels = fast_uniques(labels)
    return pd.DataFrame({"label": present_labels[present_labels != 0]})


def ensure_label_column(features_df: pd.DataFrame) -> pd.DataFrame:
    """Return the features with a `label` column, added if missing.

    Rows are matched to labels as Napari does: by the `index` column if there is one, otherwise by row position.
    """
    if "label" in features_df.columns or len(features_df.columns) == 0:
        return features_df

    if "index" in features_df.columns and pd.api.types.is_numeric_dtype(
        features_df["index"]
    ):
        labels = features_df["index"].to_numpy()
    else:
        labels = np.arange(len(features_df))

    return features_df.assign(label=labels)


class Featurizer:
    def __init__(
        self,
        featurizer_functs: Optional[List[Callable[[np.ndarray], pd.DataFrame]]] = None,
    ) -> None:
        self.featurizer_functs: List = []
        if isinstance(featurizer_functs, List):
            self.featurizer_functs.extend(featurizer_functs)

        # Features of labels erased from each layer, restored if the labels come back
        self.erased_features: dict[napari.layers.Layer, pd.DataFrame] = {}

        # Checksum of the labels and computed columns of each layer, at the last computation
        self.computed: dict[napari.layers.Layer, tuple[tuple, pd.DataFrame]] = {}

    def update_features(self, labels_layer: napari.layers.Layer) -> None:
        """Recompute the layer features, unless they are up to date."""
        if not self._is_up_to_date(labels_layer):
            self.recompute_features(labels_layer)

    def _is_up_to_date(self, labels_layer: napari.layers.Layer) -> bool:
        if labels_layer not in self.computed:
            return False

        checksum, computed_df = self.computed[labels_layer]
        features_df = sanitize_layer_features(labels_layer)

        # Other columns may have been added or edited, for example by the user or another widget
        return (
            computed_df.columns.isin(features_df.columns).all()
            and features_df[computed_df.columns].equals(computed_df)
            and isinstance(labels_layer.data, np.ndarray)
            and labels_checksum(labels_layer.data) == checksum
        )

    def recompute_features(
        self, labels_layer: napari.layers.Layer
    ) -> Optional[pd.DataFrame]:
        """
        Performs checks to sanitize a labels layer and its data, then runs featurizer functions and updates layer features.
        """
        if not isinstance(labels_layer, napari.layers.Labels):
            return

        # Sanitize labels layer data
        labels = labels_layer.data

        if not isinstance(labels, np.ndarray):
            show_warning("Labels data should be a Numpy array")
            return

        # Sanitize labels layer features
        features_df = ensure_label_column(sanitize_layer_features(labels_layer))

        checksum = labels_checksum(labels)

        # Compute the "default featurizer"
        merged_df = default_featurizer(labels)

        # Merge existing features into it (the labels currently present in the data define the rows)
        if "label" in features_df.columns:
            features_df = self._restore_erased_features(
                labels_layer, features_df, present_labels=merged_df["label"]
            )
            merged_df = self._merge_incoming_df(features_df, merged_df)

        # Compute extra feature dataframes and merge them into the layer features
        computed_cols = pd.Index(["label", "index"])
        for featurizer_func in self.featurizer_functs:
            df_incoming = featurizer_func(labels)

            if "label" not in df_incoming.columns:
                show_warning(
                    "Featurizer should output a dataframe with a 'label' column"
                )
                continue

            merged_df = self._merge_incoming_df(df_incoming, merged_df)
            computed_cols = computed_cols.union(df_incoming.columns, sort=False)

        # Napari uses the `index` column to find the features of a label on hover
        merged_df["index"] = merged_df["label"]

        # Update the layer features
        labels_layer.features = merged_df

        self.computed[labels_layer] = (
            checksum,
            labels_layer.features[computed_cols].copy(),
        )

    def _restore_erased_features(
        self,
        labels_layer: napari.layers.Layer,
        features_df: pd.DataFrame,
        present_labels: pd.Series,
    ) -> pd.DataFrame:
        """Remember the features of labels that were erased, and return the features completed with those of labels that came back."""
        # Rows without any value have nothing to remember
        value_cols = features_df.columns.difference(["label", "index"], sort=False)
        has_values = features_df[value_cols].notna().any(axis=1)
        is_present = features_df["label"].isin(present_labels)
        erased_df = features_df[~is_present & has_values]

        remembered_df = self.erased_features.get(labels_layer)
        if remembered_df is not None:
            came_back = remembered_df["label"].isin(present_labels)
            returning_df = remembered_df[came_back]
            is_outdated = remembered_df["label"].isin(erased_df["label"])
            erased_df = pd.concat([remembered_df[~came_back & ~is_outdated], erased_df])

            if len(returning_df) > 0:
                # Only fill in missing values, in columns that still exist
                returning_df = returning_df[
                    returning_df.columns.intersection(features_df.columns, sort=False)
                ]
                is_returning = features_df["label"].isin(returning_df["label"])
                filled_df = (
                    pd.concat([features_df[is_returning], returning_df])
                    .groupby("label", as_index=False)
                    .first()
                )
                features_df = pd.concat([features_df[~is_returning], filled_df])

        self.erased_features[labels_layer] = erased_df

        return features_df

    def forget_layer(self, labels_layer: napari.layers.Layer) -> None:
        """Release the features remembered for a layer."""
        self.erased_features.pop(labels_layer, None)
        self.computed.pop(labels_layer, None)

    def _merge_incoming_df(
        self, df_incoming: pd.DataFrame, df_existing: pd.DataFrame
    ) -> pd.DataFrame:
        """Add the incoming columns to the existing rows, matched by label. Shared columns are replaced by the incoming ones."""
        # The `index` column is set at the end, from the labels
        df_incoming = df_incoming.drop(columns="index", errors="ignore")

        shared_cols = df_incoming.columns.intersection(df_existing.columns).difference(
            ["label"]
        )

        return df_existing.drop(columns=shared_cols).merge(
            df_incoming, on="label", how="left"
        )


class FeaturizerWidget:
    def __init__(
        self,
        napari_viewer: napari.Viewer,
        featurizer_functs: Optional[List[Callable[[np.ndarray], pd.DataFrame]]] = None,
    ):
        self.viewer = napari_viewer

        self.featurizer_functs = Featurizer(featurizer_functs=featurizer_functs)

        # Keep track of the selected layer
        self.selected_layer = None

        # Layer events
        self.viewer.layers.selection.events.changed.connect(self._selection_changed)
        self.viewer.layers.events.inserted.connect(
            lambda e: self._selection_changed(None)
        )
        self.viewer.layers.events.removed.connect(
            lambda e: self.featurizer_functs.forget_layer(e.value)
        )
        self._selection_changed(None)

    def _selection_changed(self, event=None):
        if event is None:
            layer = self.viewer.layers.selection.active
        else:
            layer = event.source.active

        if not isinstance(layer, napari.layers.Layer):
            return

        # Connect the "paint" and "data change" events to recomputing features
        if isinstance(self.selected_layer, napari.layers.Labels):
            self.selected_layer.events.paint.disconnect(self._recompute)
            self.selected_layer.events.data.disconnect(self._recompute)

        if isinstance(layer, napari.layers.Labels):
            layer.events.data.connect(self._recompute)
            layer.events.paint.connect(self._recompute)

        self.selected_layer = layer

        # Only compute features on selection change when the layer is new or was edited
        self.featurizer_functs.update_features(layer)

    def _recompute(self, event):
        layer = event.sources[0]

        self.featurizer_functs.recompute_features(layer)
