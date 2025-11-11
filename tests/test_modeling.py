import pytest
import json
import thresholdPipeline.src.modeling as modeling
import numpy as np

@pytest.fixture
def rateTables():
    with open('data/testRateTable.json') as theFile:
        rateTables = json.load(theFile)
    return rateTables

def testLoadTrainingData(rateTables):
    thresholds, rates, uncertainties = modeling.loadTrainingData(rateTables['overall'])
    assert isinstance(thresholds, np.ndarray)
    assert isinstance(rates, np.ndarray)
    assert isinstance(uncertainties, np.ndarray)

def testTrainModel(rateTables):
    thresholds, rates, uncertainties = modeling.loadTrainingData(rateTables['overall'])
    model = modeling.trainModel(thresholds, rates, uncertainties)
    assert model is not None
