import os
import tempfile
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.metrics import roc_curve

import thresholdPipeline.src.informednessEstimates as ie


@pytest.mark.parametrize(
    "input_value, expected_output",
    [
        ((np.zeros((1,)), np.ones((1,))), 1.0),
        (
            (np.ones((1,)), np.ones((1,))),
            0.0,
        ),
        ((np.ones((1,)), np.zeros((1,))), -1.0),
    ],
)
def test_getInformedness(input_value, expected_output):
    backgroundScores, signalScores = input_value
    threshold = 0.5

    informedness = ie.getInformedness(backgroundScores, signalScores, threshold)
    assert informedness == expected_output


def testGetMaxInformedness():
    backgroundLabels = np.zeros((5,))
    signalLabels = np.ones((5,))
    backgroundScores = (np.arange(5)) / 7
    signalScores = (np.arange(5) + 2) / 7

    fprs, tprs, thresholds = roc_curve(
        np.concatenate([backgroundLabels, signalLabels], axis=0),
        np.concatenate([backgroundScores, signalScores], axis=0),
    )

    _, _, _, _ = ie.getMaxInformedness(
        backgroundScores, signalScores, fprs, tprs, thresholds
    )


def test_getInputs(mocker):
    mock_fileList = ["dummy.root"]
    mock_goodRuns = [1]
    mock_scoreName = "dummy"
    mock_limitInputs = 100

    fake_batch = MagicMock()
    fake_batch.dummy = np.ones(5)
    fake_batch.L1_ZeroBias = np.ones(5).astype(bool)
    fake_batch.run = np.ones(5)

    mocker.patch(
        "uproot.iterate",
        return_value=[
            fake_batch,
        ],
    )

    _ = ie.getInputs(
        mock_fileList,
        mock_goodRuns,
        mock_scoreName,
        mock_limitInputs,
    )


def test_getROCInfo():
    mockSignalScores = np.ones(5)
    mockBackgroundScores = np.zeros(5)
    info = ie.getROCInfo(
        signalScores=mockSignalScores,
        backgroundScores=mockBackgroundScores,
    )

    assert isinstance(info, tuple)

    tpr = info[1]
    fpr = info[0]

    assert np.mean(fpr) < np.mean(tpr)


def test_makeInformednessPlot():
    mockBackgroundScores = np.zeros(5)
    mockSignalScores = np.ones(5)
    mockRates = np.arange(10)
    mockThreshold = np.arange(10)
    signalName = "dummy"

    with tempfile.TemporaryDirectory() as tempdir:
        outputName = f"{tempdir}/dummy"
        ie.makeInformednessPlot(
            mockBackgroundScores,
            mockSignalScores,
            mockRates,
            mockThreshold,
            signalName,
            outputName,
        )

        assert os.listdir(tempdir)


def test_makeInformednessROC():
    mockRates = np.arange(5) * 1.0
    mockTpr = np.arange(5) / 5.0
    mockMIRate = 1.0
    mockMITPR = 0.99
    signalSampleName = "dummy"

    with tempfile.TemporaryDirectory() as tempdir:
        outputName = f"{tempdir}/dummy"
        ie.makeInformednessROC(
            mockRates, mockTpr, mockMIRate, mockMITPR, signalSampleName, outputName
        )

        assert os.listdir(tempdir)
