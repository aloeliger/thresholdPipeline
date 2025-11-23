import os
import tempfile

import numpy as np
import pytest
from datasketches import tdigest_float

import thresholdPipeline.src.rate_table as rate_table


@pytest.fixture
def fileList():
    return [
        "/hdfs/store/user/aloelige/ZeroBias/Operations_ZeroBias_Run2025C_Run392991_05Jun2025/250605_175628/0000/output_1.root",
    ]


@pytest.fixture
def unprescaledTriggers():
    return ["L1_SingleJet180"]


# def testGetInputs(fileList, unprescaledTriggers):
#     scores, pureFractions, pureFractionThresholds = rate_table.getInputs(
#         fileList,
#         unprescaledTriggers,
#         [
#             392991,
#         ],
#     )

#     assert scores is not None
#     assert len(pureFractions) == len(pureFractionThresholds)


def testGetInputSketch(fileList, unprescaledTriggers):
    overall_sketchEnsemble, pureFractions, pureFractionThresholds = (
        rate_table.getInputSketch(
            fileList,
            unprescaledTriggers,
            [
                392991,
            ],
        )
    )
    assert len(overall_sketchEnsemble) == 20
    assert len(pureFractions) == len(pureFractionThresholds)


@pytest.fixture
def scores():
    return [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]


# def testBootstrapScores(scores):
#     bootstrapSamples = rate_table.bootstrapScores(scores, nTrials=500)
#     sampleShape = bootstrapSamples.shape
#     assert (sampleShape[0]) == 500
#     assert (sampleShape[1]) == len(scores)


# def testMakeRateTable(scores):
#     scoreSamples = rate_table.bootstrapScores(scores, nTrials=500)
#     denom = len(scoreSamples)
#     rates = rate_table.makeRateTable(
#         scoreSamples, denom, thresholdLow=0.0, thresholdHigh=8.0, numThresholds=5
#     )
#     assert isinstance(rates, dict)
#     assert "central_value" in rates
#     assert "uncertainty" in rates


def testMakeRateTableFromSketch(scores):
    digest = tdigest_float()
    digest.update(np.array(scores))
    digest_ensemble = [digest for _ in range(20)]
    rates = rate_table.makeRateTableFromSketch(digest_ensemble)
    assert isinstance(rates, dict)
    assert "central_value" in rates
    assert "uncertainty" in rates


@pytest.fixture
def rateTable():
    return {
        "central_value": {
            1.0: 100.0,
        },
        "uncertainty": {
            1.0: 10.0,
        },
    }


@pytest.fixture
def pureRateTable():
    return {
        "central_value": {
            1.0: 80.0,
        },
        "uncertainty": {
            1.0: 10.0,
        },
    }


def testWriteRateTables(rateTable, pureRateTable):
    with tempfile.TemporaryDirectory() as tmpdir:
        rate_table.writeRateTables(rateTable, pureRateTable, tmpdir + "/rateTable.json")

        assert os.listdir(tmpdir)


@pytest.fixture
def pureFractions():
    return np.array([0.0, 0.5, 1.0])


@pytest.fixture
def pureThresholds():
    return np.array([10.0, 20.0, 30.0])


def testMakePureRateModel(pureFractions, pureThresholds, mocker):
    mocker.patch("utils.getLengthScales", return_value=(1e-6, 1e6, 0.0))
    _ = rate_table.makePureFractionModel(pureFractions, pureThresholds)


def testMakePureRates(pureFractions, pureThresholds, rateTable, mocker):
    mocker.patch("utils.getLengthScales", return_value=(1e-6, 1e6, 0.0))
    model = rate_table.makePureFractionModel(pureFractions, pureThresholds)
    pureRateTable = rate_table.makePureRates(rateTable, model)
    assert isinstance(pureRateTable, dict)
    assert "central_value" in pureRateTable
    assert "uncertainty" in pureRateTable
