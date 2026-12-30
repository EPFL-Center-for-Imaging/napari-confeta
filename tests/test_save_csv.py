import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QFileDialog

from napari_confeta import ConfigurableFeaturesTableWidget


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


@pytest.fixture
def widget(viewer):
    lab = np.zeros((10, 10), int)
    lab[0, 0] = 1
    viewer.add_labels(lab)
    return ConfigurableFeaturesTableWidget(viewer)


def test_cancelling_save_dialog_does_nothing(widget, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    # Qt returns empty strings when the dialog is cancelled
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    widget._save_csv(None)
    assert list(tmp_path.iterdir()) == []


def test_save_csv_writes_displayed_features(widget, monkeypatch, tmp_path):
    path = tmp_path / "features.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), "*.csv"))
    widget._save_csv(None)
    assert sorted(pd.read_csv(path)["label"]) == [0, 1]
