import yaml
from rich.console import Console

import src.onlineCorrectionFactorFile as onlineCorrectionFactorFile

console = Console()


def main(params):
    console.log("Making online rates...")
    console.log("Requesting information from OMS...")
    allLumiSections = onlineCorrectionFactorFile.getOMSInfo(
        run=params["onlineCorrections"]["runToUse"],
        lowLumi=params["onlineCorrections"]["lowLumi"],
        highLumi=params["onlineCorrections"]["highLumi"],
    )

    cicadaTriggers = list(params["onlineCorrections"]["cicadaTriggers"].keys())
    console.log("Filtering down to relevant triggers...")
    cicadaLumiSections = onlineCorrectionFactorFile.filterTriggers(
        response_json=allLumiSections,
        cicadaTriggers=cicadaTriggers,
    )

    rates = {}
    console.log("Collecting rates...")
    for trigger in cicadaTriggers:
        rates[trigger] = onlineCorrectionFactorFile.makeRateList(
            trigger, cicadaLumiSections
        )

        # OMS reports in Hz.
        # we change to kHz to match our table and model
        rates[trigger] = rates[trigger] / 1000.0

    console.log("Making threshold array...")
    thresholds = {}
    for trigger in cicadaTriggers:
        thresholds[trigger] = onlineCorrectionFactorFile.makeThresholdArray(
            params["onlineCorrections"]["cicadaTriggers"][trigger],
            nRates=len(rates[trigger]),
        )

    console.log("Making output file...")
    onlineCorrectionFactorFile.writeOutputFile(
        thresholds,
        rates,
        outputDir="data/",
    )

    console.log("Done!")


if __name__ == "__main__":
    with open("params.yaml") as the_file:
        params = yaml.safe_load(the_file)

    main(params)
