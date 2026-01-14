import time

import h5py
import numpy as np
import yaml
from rich.console import Console
from rich.progress import track

import src.omsUtils as ou
import src.rateDriftFile as rdf

console = Console()


def main(params):
    # Okay, here's the idea, for a list of good runs that we have,
    # we figure out what the CICADA triggers we have are, then we list out
    # Run #, Threshold, and then what the rate is.
    # I think ultimately the map we want is this:
    # (run above reference, threshold)
    # -> ratio of rates at that reference and threshold
    console.log("Making rate drift training model")
    goodRuns = params["driftModelRuns"]
    goodRuns.sort()  # make sure we process the runs in order
    cicadaTriggers = list(params["onlineCorrections"]["cicadaTriggers"].keys())
    allInputs = []
    for run in track(goodRuns, console=console):
        # implement a short sleep to prevent the script from
        # trying to ping the OMS
        time.sleep(5)
        runLumis = ou.getOMSInfo(
            run=run,
            lowLumi=params["onlineCorrections"]["lowLumi"],
            highLumi=params["onlineCorrections"]["highLumi"],
        )
        cicadaLumiSections = ou.filterTriggers(
            response_json=runLumis,
            cicadaTriggers=cicadaTriggers,
        )

        for trigger in cicadaTriggers:
            date = rdf.getRunDate(cicadaLumiSections, trigger)
            allRates = ou.makeRateList(trigger, cicadaLumiSections)
            inputs = rdf.makeInputs(allRates, params, trigger, run, date)
            allInputs.append(inputs)
    allInputs = np.array(allInputs)

    # Fix inputs so we're working on a common scale
    fixedInputs = rdf.fixInputs(allInputs)

    with h5py.File("data/rateDriftFile.h5", "w") as theFile:
        theFile.create_dataset("rateDriftData", data=fixedInputs)


if __name__ == "__main__":
    with open("params.yaml") as theFile:
        params = yaml.safe_load(theFile)

    main(params)
