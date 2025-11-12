#!/usr/bin/env python3
import ROOT
import uproot
from rich.console import Console
from rich.progress import track
from rich.live import Live
import numpy as np
#import utils as utils
from . import utils
import json
import time

console = Console()
nprng = np.random.default_rng(42)

def getInputs(fileList, unprescaledTriggers, limitInputs=None):
    file_and_tree = [x+':Events' for x in fileList]
    branches_to_load = [
        'run',
        'CICADAUnpacked_CICADAScore',
    ]+unprescaledTriggers

    test_chain = ROOT.TChain('Events')
    for fileName in fileList:
        test_chain.Add(fileName)
    if limitInputs is None:
        totalEvents = test_chain.GetEntries()
    else:
        totalEvents = min(limitInputs, test_chain.GetEntries())

    scores = []
    pure_scores = []

    used_branches = lambda x: x in branches_to_load

    with Live(console=console) as live:
        eventsProcessed=0
        processedBatches=0
        startTime = time.perf_counter()
        for batch in uproot.iterate(file_and_tree, filter_name=used_branches):
            currentTime = time.perf_counter()
            live.update(f'Processed batches: {processedBatches:5d}\nProcessed events: {eventsProcessed:8d}\nCompletion: {eventsProcessed/totalEvents:.2%}\nCurrent time: {currentTime-startTime:.3g}')
            if limitInputs is not None and eventsProcessed >= limitInputs:
                break
            scores+=list(batch.CICADAUnpacked_CICADAScore)
            #Figure out which scores are pure scores
            batch_unprescaled_triggers = np.zeros((len(batch.CICADAUnpacked_CICADAScore)))
            for unprescaled_trigger in unprescaledTriggers:
                batch_unprescaled_triggers += np.array(batch[unprescaled_trigger])
            batch_pure_events = batch_unprescaled_triggers == 0
            batch_pure_scores = list(np.array(batch.CICADAUnpacked_CICADAScore)[batch_pure_events])
            pure_scores += batch_pure_scores
        
            eventsProcessed += len(batch)
            processedBatches += 1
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
