import json
import os
import tempfile

import numpy as np
import pytest

import thresholdPipeline.src.onlineCorrectionFactorFile as onlineCorrectionFactorFile


@pytest.fixture
def response():
    with open("data/l1algorithm.json") as the_file:
        response_json = json.load(the_file)
    return response_json


def test_getOMSInfo(response, mocker):
    def mock_authParams():
        return {}

    def mock_json():
        return response

    mock_auth = mocker.Mock()
    mock_auth.authparams = mock_authParams

    mock_response = mocker.Mock()
    mock_response.json = mock_json

    mocker.patch("tsgauth.oidcauth.DeviceAuth", return_value=mock_auth)
    mocker.patch("requests.get", return_value=mock_response)

    response_json = onlineCorrectionFactorFile.getOMSInfo(
        run=398368,
        lowLumi=10,
        highLumi=10,
    )

    assert response_json == response


@pytest.fixture
def cicadaTriggers():
    return [
        "L1_CICADA_VLoose",
        "L1_CICADA_Loose",
        "L1_CICADA_Medium",
        "L1_CICADA_Tight",
        "L1_CICADA_VTight",
        "L1_CICADA_VVTight",
        "L1_CICADA_VVVTight",
        "L1_CICADA_VVVVTight",
    ]


def test_filterTriggers(cicadaTriggers, response):
    triggers = onlineCorrectionFactorFile.filterTriggers(
        response, cicadaTriggers=cicadaTriggers
    )

    assert "L1_CICADA_VLoose" in triggers
    assert triggers["L1_CICADA_VLoose"] != []

    assert "L1_CICADA_Loose" in triggers
    assert triggers["L1_CICADA_Loose"] != []

    assert "L1_CICADA_Medium" in triggers
    assert triggers["L1_CICADA_Medium"] != []

    assert "L1_CICADA_Tight" in triggers
    assert triggers["L1_CICADA_Tight"] != []

    assert "L1_CICADA_VTight" in triggers
    assert triggers["L1_CICADA_VTight"] != []

    assert "L1_CICADA_VVTight" in triggers
    assert triggers["L1_CICADA_VVTight"] != []

    assert "L1_CICADA_VVVTight" in triggers
    assert triggers["L1_CICADA_VVVTight"] != []

    assert "L1_CICADA_VVVVTight" in triggers
    assert triggers["L1_CICADA_VVVVTight"] != []


def test_makeRateList(cicadaTriggers, response):
    triggers = onlineCorrectionFactorFile.filterTriggers(
        response, cicadaTriggers=cicadaTriggers
    )

    rateList = onlineCorrectionFactorFile.makeRateList("L1_CICADA_Medium", triggers)

    assert isinstance(rateList, np.ndarray)
    assert len(rateList) > 0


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
