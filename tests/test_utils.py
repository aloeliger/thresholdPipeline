import pytest
import thresholdPipeline.src.utils as utils
import os
import numpy as np

def testBuildFileList(mocker):
    filePath = '/hdfs/store/user/aloelige/ZeroBias/Operations_ZeroBias_Run2025C_Run392991_05Jun2025'

    mocker.patch(
        'os.walk',
        return_value=[
            (
                '/hdfs/store/user/aloelige/ZeroBias/Operations_ZeroBias_Run2025C_Run392991_05Jun2025',
                [],
                ['file1.root', 'file2.root', 'file3.root']
            ),
        ]
    )
    fullFileList = utils.buildFileList(filePath)

    assert fullFileList != []
    assert fullFileList == [
        '/hdfs/store/user/aloelige/ZeroBias/Operations_ZeroBias_Run2025C_Run392991_05Jun2025/file1.root',
        '/hdfs/store/user/aloelige/ZeroBias/Operations_ZeroBias_Run2025C_Run392991_05Jun2025/file2.root',
        '/hdfs/store/user/aloelige/ZeroBias/Operations_ZeroBias_Run2025C_Run392991_05Jun2025/file3.root',
    ]

def testConvertEffToRate():
    zerokHz = utils.convertEffToRate(0.0)
    assert zerokHz == 0.0
    nonZerokHz = utils.convertEffToRate(0.5)
    assert nonZerokHz != 0.0

def testConvertRateToEff():
    assert utils.convertRateToEff(100.0) != 0.0
    assert utils.convertRateToEff(0.0) == 0.0

@pytest.fixture
def thresholds():
    return np.array(
        [0.0, 2.0, 1.0, 3.0, 4.0, 4.0, 8.0, 9.0, 6.0, 5.0]
    )

def testGetLengthScales(thresholds):
    lengthScaleLow, lengthScaleHigh, lengthScaleMidpoint = utils.getLengthScales(thresholds)

    assert(lengthScaleLow == 1.0)
    assert(lengthScaleHigh == 2.0)
    assert(lengthScaleMidpoint == 1.5)
