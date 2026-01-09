import os
import tempfile
from unittest.mock import MagicMock

import numpy as np

import thresholdPipeline.src.onlineModeling as om


def testGetOnlineCorrectionModel():
    _ = om.getOnlineCorrectionModel()
    _ = om.getOnlineCorrectionModel(5.0)


def testScanBestModel():
    mock_x = np.arange(10)
    mock_y = np.arange(10) * 1 / 10.0

    _ = om.scanBestModel(mock_x, mock_y)


def testMakeModelEvaluationPlot():
    mock_model = MagicMock()
    mock_predict = MagicMock()
    mock_predict.return_value = np.arange(10) * 1 / 10.0
    mock_model.predict = mock_predict

    x = np.arange(10) * 1.0
    y = np.arange(10) * 1.0

    with tempfile.TemporaryDirectory() as tempdir:
        output_name = f"{tempdir}/dummy"

        om.makeModelEvaluationPlot(mock_model, x, y, output_name)

        assert os.listdir(tempdir)
