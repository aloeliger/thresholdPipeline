#!/usr/bin/env python3
import uproot
from rich.console import Console
from rich.progress import track
import numpy as np
import thresholdPipeline.src.utils as utils
import json

console = Console()
nprng = np.random.default_rng(42)

def getInputs(fileList, unprescaledTriggers):
    file_and_tree = [x+':Events' for x in fileList]
    branches_to_load = [
        'run',
        'CICADAUnpacked_CICADAScore',
    ]+unprescaledTriggers

    scores = []
    pure_scores = []

    used_branches = lambda x: x in branches_to_load

    for batch in track(uproot.iterate(file_and_tree, filter_name=used_branches), console=console, description='Loading data from files'):
        scores+=list(batch.CICADAUnpacked_CICADAScore)
        #Figure out which scores are pure scores
        batch_unprescaled_triggers = np.zeros((len(batch.CICADAUnpacked_CICADAScore)))
        for unprescaled_trigger in unprescaledTriggers:
            batch_unprescaled_triggers += np.array(batch[unprescaled_trigger])
        batch_pure_events = batch_unprescaled_triggers == 0
        batch_pure_scores = list(np.array(batch.CICADAUnpacked_CICADAScore)[batch_pure_events])
        pure_scores += batch_pure_scores
    scores = np.array(scores)
    pure_scores = np.array(pure_scores)
    return scores, pure_scores

def bootstrapScores(scores, nTrials=3000):
    score_samples = []
    for i in track(range(nTrials), description='Bootstrapping rate table', console=console):
        sample = nprng.choice(scores, size=len(scores), replace=True)
        score_samples.append(sample)
    return np.array(score_samples)

def makeRateTable(scoreSamples, denom, thresholdLow=0.0, thresholdHigh=256.0, numThresholds=(256*4+1)):
    thresholds = np.linspace(
        thresholdLow,
        thresholdHigh,
        num=numThresholds
    )

    #make the efficiencies
    effSamples={}
    for threshold in track(thresholds, description='Making efficiency per threshold', console=console):
        effSample=[]
        for scoreSample in scoreSamples:
            # we have to specify the denominator number
            # because in the case of the pure scores, the length of the sample
            #is not representative of the true denominator for the total rate
            #i.e. can't compare pure above threshold to pure because the total rate we compare, 40 MHz, to is not just pure
            eff = np.sum(scoreSample >= threshold) / denom
            effSample.append(eff)
        effSamples[threshold] = np.array(effSample)
    rateTable = {}
    rateTable['central_value'] = {}
    rateTable['uncertainty'] = {}
    
    for threshold in effSamples:
        rates = utils.convertEffToRate(effSamples[threshold])
        meanRate = np.mean(rates)
        stdRate = np.std(rates)
        rateTable['central_value'][threshold] = meanRate
        rateTable['uncertainty'][threshold] = stdRate

    return rateTable

def writeRateTables(rateTable, pureRateTable, outputLocation):
    totalRateTable = {
        'overall': rateTable,
        'pure': pureRateTable,
    }

    with open(outputLocation, 'w') as the_file:
        json.dump(
            totalRateTable,
            the_file,
            indent=3
        )
