import datetime

import numpy as np
from rich.console import Console

console = Console()


def makeInputs(rates, params, trigger, run, date):
    threshold = params["onlineCorrections"]["cicadaTriggers"][trigger]
    meanRate = np.mean(rates)
    return [run, threshold, meanRate, date]


def getRunDate(lumiInfo, trigger):
    dates = []
    for lumiSection in lumiInfo[trigger]:
        date = datetime.datetime.fromisoformat(
            lumiSection["attributes"]["start_time"][:-1]
        )
        dates.append(date)
    return dates[0]  # just accept the first date we look at


def fixInputs(unmodifiedInputs):
    # Figure out what our reference run is
    # Inputs come in as (run, threshold, rate)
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
        # console.print(reference)
        referenceEntry = unmodifiedInputs[reference]
        referenceRate = referenceEntry[2]
        referenceDate = referenceEntry[3]
        # print(reference)
        # print(unmodifiedInputs.shape)
        # print(referenceEntry.shape)
        console.log()
        console.log(f"reference run: {referenceEntry[0]}")
        console.log(f"Reference threshold: {referenceEntry[1]}")
        console.log(f"Reference rate: {referenceEntry[2]}")
        console.log(f"Reference date: {referenceDate}")
        console.log(f"Run rate: {unmodifiedInputs[i, 2]}")
        console.log(f"Run date: {unmodifiedInputs[i, 3]}")
        rateRatio = unmodifiedInputs[i, 2] / referenceRate
        adjustedRun = unmodifiedInputs[i, 0] - referenceRun
        inputRate = referenceRate / 1000.0
        adjustedDate = (unmodifiedInputs[i, 3] - referenceDate).days
        adjustedInput = [adjustedRun, inputRate, rateRatio, threshold, adjustedDate]
        console.log(f"Days: {adjustedDate}")
        console.log(f"Ratio: {rateRatio}")
        console.log(f"Adjusted run: {adjustedRun}")
        console.log(f"Threshold: {threshold}")
        console.log()
        # print(adjustedInput)
        allInputs.append(adjustedInput)
    # outputs are:
    # (adjusted run, refernce rate of the threshold, rate ratio at this run, threshold)
    allInputs = np.array(allInputs)
    return allInputs
