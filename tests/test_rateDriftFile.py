import numpy as np
import pytest

import thresholdPipeline.src.rateDriftFile as rdf


def test_makeInputs():
    rates = [1, 2, 3]
    params = {"onlineCorrections": {"cicadaTriggers": {"dummy": 10.0}}}
    trigger = "dummy"
    run = 1

    inputs = rdf.makeInputs(rates, params, trigger, run)
    assert inputs[0] == 1
    assert inputs[1] == 10.0
    assert inputs[2] == 2.0


@pytest.mark.parametrize(
    "inputs, expectedOutput",
    [
        (
            np.array([[1, 10.0, 2.0]]),
            np.array([[0, 2.0 / 1000.0, 1.0, 10.0]]),
        ),
        (
            np.array([[1, 10.0, 2.0], [2, 10.0, 4.0]]),
            np.array([[0, 2.0 / 1000.0, 1.0, 10.0], [1, 2.0 / 1000.0, 2.0, 10.0]]),
        ),
    ],
)
def test_fixInputs(inputs, expectedOutput):
    output = rdf.fixInputs(inputs)
    assert np.array_equal(output, expectedOutput)
