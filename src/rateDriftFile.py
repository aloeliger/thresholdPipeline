import numpy as np


def makeInputs(rates, params, trigger, run):
    threshold = params["onlineCorrections"]["cicadaTriggers"][trigger]
    meanRate = np.mean(rates)
    return [run, threshold, meanRate]


def fixInputs(unmodifiedInputs):
    # Figure out what our reference run is
    referenceRun = np.min(unmodifiedInputs[:, 0])
    allInputs = []
    for i in range(len(unmodifiedInputs)):
        threshold = unmodifiedInputs[i, 1]
        # let's find the reference rate for this
        reference = np.where(
            (unmodifiedInputs[:, 0] == referenceRun)
            & (unmodifiedInputs[:, 1] == threshold)
        )
        assert len(reference) == 1, "Found more than one dimension fixing inputs"
        reference = reference[0]  # Gets the array back?
        assert len(reference) == 1, (
            "Found more than one index matching the reference fixing inputs"
        )
        reference = reference[0]
        # reference = reference[0] # Gets the the actual index
        # print(reference.shape)
        referenceEntry = unmodifiedInputs[reference]
        # print(reference)
        # print(unmodifiedInputs.shape)
        # print(referenceEntry.shape)
        rateRatio = unmodifiedInputs[i, 2] / referenceEntry[2]
        adjustedRun = unmodifiedInputs[i, 0] - referenceRun
        adjustedInput = [adjustedRun, threshold, rateRatio]
        # print(adjustedInput)
        allInputs.append(adjustedInput)
    allInputs = np.array(allInputs)
    return allInputs
