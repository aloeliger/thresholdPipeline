import pytest
import thresholdPipeline.src.rate_table as rate_table
import tempfile
import os

@pytest.fixture
def fileList():
    return [
        '/hdfs/store/user/aloelige/ZeroBias/Operations_ZeroBias_Run2025C_Run392991_05Jun2025/250605_175628/0000/output_1.root',
    ]

@pytest.fixture
def unprescaledTriggers():
    return [
        'L1_SingleJet180'
    ]

def testGetInputs(fileList, unprescaledTriggers):
    scores, pure_scores = rate_table.getInputs(fileList, unprescaledTriggers)

    assert scores is not None
    assert pure_scores is not None

@pytest.fixture
def scores():
    return [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]

def testBootstrapScores(scores):
    bootstrapSamples = rate_table.bootstrapScores(scores, nTrials=500)
    sampleShape = bootstrapSamples.shape
    assert(sampleShape[0]) == 500
    assert(sampleShape[1]) == len(scores)

def testMakeRateTable(scores):
    scoreSamples = rate_table.bootstrapScores(scores, nTrials=500)
    denom = len(scoreSamples)
    rates = rate_table.makeRateTable(scoreSamples, denom, thresholdLow=0.0, thresholdHigh=8.0, numThresholds=5)
    assert isinstance(rates, dict)
    assert 'central_value' in rates
    assert 'uncertainty' in rates

@pytest.fixture
def rateTable():
    return {1.0: 100.0}

@pytest.fixture
def pureRateTable():
    return {1.0: 50.0}

def testWriteRateTables(rateTable, pureRateTable):
    with tempfile.TemporaryDirectory() as tmpdir:
        rate_table.writeRateTables(rateTable, pureRateTable, tmpdir+'/rateTable.json')

        assert(os.listdir(tmpdir))
