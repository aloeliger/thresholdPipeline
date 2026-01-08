import json
import os
import tempfile
from unittest.mock import MagicMock

import numpy as np
import pytest

import thresholdPipeline.src.modeling as modeling


@pytest.fixture
def rateTables():
    with open("data/testRateTable.json") as theFile:
        rateTables = json.load(theFile)
    return rateTables


def testLoadTrainingData(rateTables):
    thresholds, rates, uncertainties = modeling.loadTrainingData(rateTables["overall"])
    assert isinstance(thresholds, np.ndarray)
    assert isinstance(rates, np.ndarray)
    assert isinstance(uncertainties, np.ndarray)


def testTrainModel(rateTables, mocker):
    thresholds, rates, uncertainties = modeling.loadTrainingData(rateTables["overall"])
    model = modeling.trainModel(thresholds, rates, uncertainties)
    assert model is not None


def testMakeRatePlot(mocker):
    rate_table = {
        "central_value": {
            "1.0": 1.0,
            "2.0": 2.0,
        },
        "uncertainty": {
            "1.0": 1.0,
            "2.0": 2.0,
        },
    }
    mock_model = MagicMock()
    mock_predict = MagicMock()
    mock_predict.return_value = (np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    mock_model.predict = mock_predict

    with tempfile.TemporaryDirectory() as tempdir:
        name = f"{tempdir}/dummy"
        modeling.makeRatePlot(rate_table, mock_model, name)
        print(os.listdir(tempdir))
        assert os.listdir(tempdir)
