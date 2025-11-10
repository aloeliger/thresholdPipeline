import pytest
import thresholdPipeline.src.utils as utils
import os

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
