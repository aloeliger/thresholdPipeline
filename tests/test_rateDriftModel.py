import os
import tempfile
from unittest.mock import MagicMock

import numpy as np
from sklearn.pipeline import Pipeline

import thresholdPipeline.src.rateDriftModel as rdm


def testGetRateDriftModel():
    model = rdm.getRateDriftModel()
    assert isinstance(model, Pipeline)


def testScanBestModel(mocker):
    mock_x = np.arange(20).reshape((10, 2))
    mock_y = np.arange(10) * 1 / 10.0
    mock_y = mock_y.reshape((10, 1))

    _ = rdm.scanBestModel(mock_x, mock_y)


def testMakeRateDriftPlot():
    mock_x = np.arange(20).reshape((10, 2))
    mock_y = np.arange(10) * (1.0 / 10.0)
    thresholds = np.concatenate([np.zeros(5), np.ones(5)])
    mockModel = MagicMock()
    mockModel.predict = MagicMock()
    mockModel.predict.return_value = np.arange(1000) * (1.0 / 10.0)

    with tempfile.TemporaryDirectory() as tempdir:
        fullName = f"{tempdir}/dummy"
        rdm.makeRateDriftPlot(mock_x, mock_y, mockModel, thresholds, fullName)

        assert os.listdir(tempdir)
