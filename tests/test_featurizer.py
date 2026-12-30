import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pytest

from napari_confeta._featurizer import Featurizer


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


def test_default_featurizer_tracks_label_changes(viewer):
    lab = np.zeros((10, 10), int)
    lab[0, 0] = 1
    lab[2, 2] = 2
    layer = viewer.add_labels(lab)
    featurizer = Featurizer()
    featurizer.recompute_features(layer)
    assert layer.features["label"].tolist() == [0, 1, 2]

    # A newly painted label appears in the features
    layer.data[5, 5] = 7
    featurizer.recompute_features(layer)
    assert 7 in layer.features["label"].tolist()

    # A label erased from the data no longer carries features
    layer.features = layer.features.assign(area=1.0)
    layer.data[2, 2] = 0
    featurizer.recompute_features(layer)
    feats = layer.features.set_index("label")
    assert np.isnan(feats.loc[2, "area"])
    assert feats.loc[1, "area"] == 1.0


def test_empty_labels_with_custom_featurizer(viewer):
    import pandas as pd
    from skimage.measure import regionprops_table

    def area(labels):
        return pd.DataFrame(regionprops_table(labels, properties=["label", "area"]))

    layer = viewer.add_labels(np.zeros((10, 10), int))
    Featurizer([area]).recompute_features(layer)
    assert layer.features["label"].tolist() == [0]


@pytest.mark.parametrize("widget_name", ["ConfigurableFeaturesTableWidget", "FeaturesColorWidget"])
def test_features_without_label_column_are_kept(viewer, widget_name):
    import pandas as pd

    import napari_confeta

    lab = np.zeros((10, 10), int)
    lab[0, 0] = 1
    lab[2, 2] = 2
    lab[4, 4] = 3
    # Without an `index` column, napari matches rows to labels by position
    features = pd.DataFrame({"area": [0, 4, 9, 25], "cls": list("zabc")})
    layer = viewer.add_labels(lab, features=features)
    getattr(napari_confeta, widget_name)(viewer)

    assert layer.features["label"].tolist() == [0, 1, 2, 3]
    assert layer.features["area"].tolist() == [0, 4, 9, 25]
    assert layer.features["cls"].tolist() == list("zabc")


def test_features_with_index_column_are_matched_by_index(viewer):
    import pandas as pd

    lab = np.zeros((10, 10), int)
    lab[0, 0] = 1
    lab[2, 2] = 3
    features = pd.DataFrame({"index": [3, 1], "area": [25.0, 4.0]})
    layer = viewer.add_labels(lab, features=features)
    Featurizer().recompute_features(layer)

    feats = layer.features.set_index("label")
    assert feats.loc[1, "area"] == 4.0
    assert feats.loc[3, "area"] == 25.0
