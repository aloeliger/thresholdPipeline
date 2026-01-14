import os
import tempfile
from unittest.mock import MagicMock

import numpy as np
from sklearn.metrics import roc_curve

import thresholdPipeline.src.informednessEstimates as ie


def testGetMaxInformedness():
    backgroundScores = np.arange(5) / 10.0
    signalScores = np.arange(5) / 5.0
    backgroundLabels = np.zeros((5,))
    signalLabels = np.ones((5,))

    fprs, tprs, thresholds = roc_curve(
        np.concatenate([backgroundLabels, signalLabels], axis=0),
        np.concatenate([backgroundScores, signalScores], axis=0),
    )

    _, _, _, _ = ie.getMaxInformedness(fprs, tprs, thresholds)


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
    informednesses = np.arange(10) / 10.0
    mockRates = np.arange(10)
    mockThreshold = np.arange(10)
    signalName = "dummy"

    with tempfile.TemporaryDirectory() as tempdir:
        outputName = f"{tempdir}/dummy"
        ie.makeInformednessPlot(
            informednesses,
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
