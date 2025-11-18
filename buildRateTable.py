#!/usr/bin/env python3
#Build the pure and overall rate table for making rate models for CICADA
import ROOT
import uproot
from rich.console import Console
import numpy as np
import yaml
import json
import src.utils as utils
import src.rate_table as rateTableUtils
import joblib

console = Console()

def main(params):
    console.log('Build rate table - start')

    filesPath = params['files_path']

    allFiles = utils.buildFileList(filesPath)

    console.log('Making sketch')
    overall_sketches, pureFractions, pureFractionThresholds = rateTableUtils.getInputSketch(
        allFiles,
        params['unprescaled_triggers'],
        params['goodRuns'],
        scoreName = params['score_name'],
        thresholdLow=params['thresholdLow'],
        thresholdHigh=params['thresholdHigh'],
        nThresholds=params['nThresholds'],
        limitInputs=params['limitInputs']
    )
    # overallScores, pureFractions, pureFractionThresholds = rateTableUtils.getInputs(
    #     allFiles,
    #     params['unprescaled_triggers'],
    #     params['goodRuns'],
    #     scoreName = params['score_name'],
    #     thresholdLow=params['thresholdLow'],
    #     thresholdHigh=params['thresholdHigh'],
    #     nThresholds=params['nThresholds'],
    #     limitInputs=params['limitInputs']
    # )

    

    console.log('making rates for overall rates')
    rateTable = rateTableUtils.makeRateTableFromSketch(
        overall_sketches,
        thresholdLow = params['thresholdLow'],
        thresholdHigh = params['thresholdHigh'],
        numThresholds = params['nThresholds'],

    )
    # rateTable = rateTableUtils.makeRateTable(
    #     rateTableUtils.bootstrapScores(overallScores),
    #     denom = len(overallScores),
    #     thresholdLow = params['thresholdLow'],
    #     thresholdHigh = params['thresholdHigh'],
    #     numThresholds = params['nThresholds'],
    # )

    console.log('Modeling pure fractions')
    pureFractionModel = rateTableUtils.makePureFractionModel(
        pureFractions,
        pureFractionThresholds,
    )
    
    console.log('making rates for pure rates')
    pureRateTable = rateTableUtils.makePureRates(
        rateTable,
        pureFractionModel
    )

    console.log('Writing rate tables')
    rateTableUtils.writeRateTables(
        rateTable,
        pureRateTable,
        "data/rateTable.json",
    )

    console.log('Writing pure fraction model')
    joblib.dump(pureFractionModel, "data/pure_fraction_model.joblib")
    
    console.log('Done with rate tables')


if __name__ == '__main__':
    with open('params.yaml', 'r') as the_file:
        params = yaml.safe_load(the_file)

    main(params)
