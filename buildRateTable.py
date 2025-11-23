#!/usr/bin/env python3
"""
Build the pure and overall rate table for making rate models for CICADA
"""

import joblib
import yaml
from rich.console import Console

import thresholdPipeline.src.rate_table as rateTableUtils
import thresholdPipeline.src.utils as utils

console = Console()


def main(params):
    console.log("Build rate table - start")

    filesPath = params["files_path"]

    allFiles = utils.buildFileList(filesPath)

    console.log("Making sketch")
    sketches, pFractions, pFracThresholds = rateTableUtils.getInputSketch(
        allFiles,
        params["unprescaled_triggers"],
        params["goodRuns"],
        scoreName=params["score_name"],
        thresholdLow=params["thresholdLow"],
        thresholdHigh=params["thresholdHigh"],
        nThresholds=params["nThresholds"],
        limitInputs=params["limitInputs"],
    )
    # overallScores, pFractions, pFracThresholds = rateTableUtils.getInputs(
    #     allFiles,
    #     params['unprescaled_triggers'],
    #     params['goodRuns'],
    #     scoreName = params['score_name'],
    #     thresholdLow=params['thresholdLow'],
    #     thresholdHigh=params['thresholdHigh'],
    #     nThresholds=params['nThresholds'],
    #     limitInputs=params['limitInputs']
    # )

    console.log("making rates for overall rates")
    rateTable = rateTableUtils.makeRateTableFromSketch(
        sketches,
        thresholdLow=params["thresholdLow"],
        thresholdHigh=params["thresholdHigh"],
        numThresholds=params["nThresholds"],
    )
    # rateTable = rateTableUtils.makeRateTable(
    #     rateTableUtils.bootstrapScores(overallScores),
    #     denom = len(overallScores),
    #     thresholdLow = params['thresholdLow'],
    #     thresholdHigh = params['thresholdHigh'],
    #     numThresholds = params['nThresholds'],
    # )

    console.log("Modeling pure fractions")
    pureFractionModel = rateTableUtils.makePureFractionModel(
        pFractions,
        pFracThresholds,
    )

    console.log("making rates for pure rates")
    pureRateTable = rateTableUtils.makePureRates(rateTable, pureFractionModel)

    console.log("Writing rate tables")
    rateTableUtils.writeRateTables(
        rateTable,
        pureRateTable,
        "data/rateTable.json",
    )

    console.log("Writing pure fraction model")
    joblib.dump(pureFractionModel, "data/pure_fraction_model.joblib")

    console.log("Done with rate tables")


if __name__ == "__main__":
    with open("params.yaml") as the_file:
        params = yaml.safe_load(the_file)

    main(params)
