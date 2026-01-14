import datetime

import numpy as np
import pytest

import thresholdPipeline.src.rateDriftFile as rdf


def test_makeInputs():
    rates = [1, 2, 3]
    params = {"onlineCorrections": {"cicadaTriggers": {"dummy": 10.0}}}
    trigger = "dummy"
    date = datetime.datetime.now()
    run = 1

    inputs = rdf.makeInputs(rates, params, trigger, run, date)
    assert inputs[0] == 1
    assert inputs[1] == 10.0
    assert inputs[2] == 2.0


def test_getRunDate():
    mockLumiInfo = {
        "dummy": [
            {
                "attributes": {"start_time": "2025-10-21T00:10:03Z"},
            }
        ]
    }

    _ = rdf.getRunDate(mockLumiInfo, "dummy")


@pytest.mark.parametrize(
    "inputs, expectedOutput",
    [
        (
            np.array([[1, 10.0, 2.0, datetime.datetime.now()]]),
            np.array([[0, 2.0 / 1000.0, 1.0, 10.0, 0]]),
        ),
        (
            np.array(
                [
                    [1, 10.0, 2.0, datetime.datetime.now()],
                    [2, 10.0, 4.0, datetime.datetime.now()],
                ]
            ),
            np.array(
                [[0, 2.0 / 1000.0, 1.0, 10.0, 0], [1, 2.0 / 1000.0, 2.0, 10.0, 0]]
            ),
        ),
    ],
)
def test_fixInputs(inputs, expectedOutput):
    output = rdf.fixInputs(inputs)
    assert np.array_equal(output, expectedOutput)
