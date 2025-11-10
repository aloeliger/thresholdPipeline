#!/usr/bin/env python3
#Build the pure and overall rate table for making rate models for CICADA
import ROOT
import uproot
from rich.console import Console
import numpy as np
import yaml
import json
import thresholdPipeline.src.utils as utils
import thresholdPipeline.src.rate_table as rateTableUtils

console = Console()

def main(params):
    console.log('Build rate table - start')

    filesPath = params['files_path']

    allFiles = utils.buildFileList(filesPath)

    
    scores, pureScores = rateTableUtils.getInputs(allFiles, params['unprescaled_triggers'])
    nEvents = len(scores)

    rateTable = rateTableUtils.makeRateTable(
        rateTableUtils.bootstrapScores(scores),
        denom = nEvents,
        thresholdLow = params['thresholdLow'],
        thresholdHigh = params['thresholdHigh'],
        numThresholds = params['nThresholds'],
    )

    pureRateTable = rateTableUtils.makeRateTable(
        rateTableutils.bootstrapScores(pureScores),
        denom = nEvents,
        thresholdLow = params['thresholdLow'],
        thresholdHigh = params['thresholdHigh'],
        numThresholds = params['nThresholds'],
    )

    rateTableUtils.writeRateTables(
        rateTable,
        pureRateTable,
        params['rateTableOutput'],
    )

if __name__ == '__main__':
    with open('params.yaml', 'r') as the_file:
        params = yaml.safe_load(the_file)

    main(params)
