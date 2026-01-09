import os
import tempfile

import thresholdPipeline.src.onlineCorrectionFactorFile as onlineCorrectionFactorFile


def test_makeThresholdArray():
    thresholdArray = onlineCorrectionFactorFile.makeThresholdArray(10.0, 100)

    assert len(thresholdArray) == 100


def test_writeOutputFile():
    with tempfile.TemporaryDirectory() as tempdir:
        onlineCorrectionFactorFile.writeOutputFile(
            triggerThresholds={
                "CICADA": [20.0],
            },
            triggerRates={
                "CICADA": [1.5],
            },
            outputDir=tempdir,
        )

        assert os.listdir(tempdir)
