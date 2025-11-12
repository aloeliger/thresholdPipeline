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

console = Console()

def main(params):
    console.log('Build rate table - start')

    filesPath = params['files_path']

    allFiles = utils.buildFileList(filesPath)

    scores, pureScores = rateTableUtils.getInputs(
        allFiles,
        params['unprescaled_triggers'],
        limitInputs=params['limitInputs'],
    )
    nEvents = len(scores)

    console.log('Bootstrapping and making rates for overall rates')
    rateTable = rateTableUtils.makeRateTable(
        rateTableUtils.bootstrapScores(
            scores,
            nTrials=params['bootstrapTrials'],
        ),
        denom = nEvents,
        thresholdLow = params['thresholdLow'],
        thresholdHigh = params['thresholdHigh'],
        numThresholds = params['nThresholds'],
    )

    console.log('Bootstrapping and making rates for pure rates')
    pureRateTable = rateTableUtils.makeRateTable(
        rateTableUtils.bootstrapScores(
            pureScores,
            nTrials=params['bootstrapTrials'],
        ),
        denom = nEvents,
        thresholdLow = params['thresholdLow'],
        thresholdHigh = params['thresholdHigh'],
        numThresholds = params['nThresholds'],
    )

    console.log('Writing rate tables')
    rateTableUtils.writeRateTables(
        rateTable,
        pureRateTable,
        "data/rateTable.json",
    )
    console.log('Done with rate tables')

if __name__ == '__main__':
    with open('params.yaml', 'r') as the_file:
        params = yaml.safe_load(the_file)

    main(params)
