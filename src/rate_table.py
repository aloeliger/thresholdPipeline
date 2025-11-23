#!/usr/bin/env python3
import json
import time
from typing import Optional

import numpy as np
import uproot
from datasketches import tdigest_float
from rich.console import Console
from rich.live import Live
from ROOT import TChain  # pyright: ignore [reportAttributeAccessIssue]
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process import kernels as gpkernels
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# import utils as utils
from . import utils

console = Console()
nprng = np.random.default_rng(42)


def getInputSketch(
    fileList: list[str],
    unprescaledTriggers: list[str],
    goodRuns: list,
    scoreName: str = "CICADAUnpacked_CICADAScore",
    thresholdLow: float = 0.0,
    thresholdHigh: float = 256.0,
    nThresholds: int = 257,
    limitInputs: Optional[int] = None,
    ntdigest: int = 20,
) -> tuple:
    fileAndTree = [x + ":Events" for x in fileList]
    branchesToLoad = [
        "run",
        scoreName,
        "L1_ZeroBias",
    ] + unprescaledTriggers

    test_chain = TChain("Events")
    for fileName in fileList:
        test_chain.Add(fileName)
    if limitInputs is None:
        totalEvents = test_chain.GetEntries()
    else:
        totalEvents = min(limitInputs, test_chain.GetEntries())
    console.log(f"Aiming to process: {totalEvents:>10d} Events")

    def usedBranches(x):
        return x in branchesToLoad

    overall_tsketchEnsemble = [tdigest_float(k=50000) for _ in range(ntdigest)]

    counts = None
    pureCounts = None
    pureFractionThresholds = np.linspace(
        np.array(thresholdLow),
        np.array(thresholdHigh),
        num=nThresholds,
        endpoint=True,
    )

    with Live(console=console) as live:
        eventsProcessed = 0
        processedBatches = 0
        startTime = time.perf_counter()
        for batch in uproot.iterate(
            fileAndTree, filter_name=usedBranches, step_size="1 GB"
        ):
            if limitInputs is not None and eventsProcessed >= limitInputs:
                break

            scores = np.array(getattr(batch, scoreName))
            batch_unprescaled_triggers = np.zeros(len(getattr(batch, scoreName)))
            zeroBias_trigger = np.array(batch.L1_ZeroBias)  # pyright: ignore
            for unprescaled_trigger in unprescaledTriggers:
                batch_unprescaled_triggers += np.array(batch[unprescaled_trigger])  # pyright: ignore
            batch_pure_events = batch_unprescaled_triggers == 0
            run_mask = np.isin(np.array(batch.run), goodRuns)  # pyright: ignore

            batch_pure_scores = np.array(getattr(batch, scoreName))[
                batch_pure_events & zeroBias_trigger & run_mask
            ]
            scores = scores[zeroBias_trigger & run_mask]

            split_scores = np.array_split(scores, ntdigest)
            for index, score_array in enumerate(split_scores):
                overall_tsketchEnsemble[index].update(score_array)

            if counts is None:
                counts, _ = np.histogram(
                    scores,
                    bins=pureFractionThresholds,
                )
                pureCounts, _ = np.histogram(
                    batch_pure_scores, bins=pureFractionThresholds
                )
            else:
                counts += np.histogram(scores, bins=pureFractionThresholds)[0]
                pureCounts += np.histogram(
                    batch_pure_scores, bins=pureFractionThresholds
                )[0]
            eventsProcessed += len(batch)
            processedBatches += 1
            currentTime = time.perf_counter()
            live.update(
                f"""
                Processed batches: {processedBatches:5d}
                Processed events: {eventsProcessed:8d}
                Completion: {eventsProcessed / totalEvents:.2%}
                Current time: {currentTime - startTime:.3g}
                Average batch size {eventsProcessed / processedBatches:0.1f}
                Average batch time: {(currentTime - startTime) / processedBatches:.4g}s
                """
            )
    pureFractions = pureCounts / counts  # pyright: ignore
    pureFractionThresholds = (
        pureFractionThresholds[:-1] + pureFractionThresholds[1:]
    ) / 2.0
    nonNaNEntries = ~np.isnan(pureFractions)
    pureFractions = pureFractions[nonNaNEntries]
    pureFractionThresholds = pureFractionThresholds[nonNaNEntries]
    return overall_tsketchEnsemble, pureFractions, pureFractionThresholds


# def getInputs(
#     fileList,
#     unprescaledTriggers,
#     goodRuns,
#     scoreName="CICADAUnpacked_CICADAScore",
#     thresholdLow=0.0,
#     thresholdHigh=256.0,
#     nThresholds=257,
#     limitInputs=None,
# ):
#     file_and_tree = [x + ":Events" for x in fileList]
#     branches_to_load = [
#         "run",
#         scoreName,
#         "L1_ZeroBias",
#     ] + unprescaledTriggers

#     test_chain = ROOT.TChain("Events")
#     for fileName in fileList:
#         test_chain.Add(fileName)
#     if limitInputs is None:
#         totalEvents = test_chain.GetEntries()
#     else:
#         totalEvents = min(limitInputs, test_chain.GetEntries())

#     scores = []

#     def used_branches(x):
#         return x in branches_to_load

#     counts = None
#     pureCounts = None
#     pureFractionThresholds = np.linspace(
#         thresholdLow,
#         thresholdHigh,
#         num=nThresholds,
#         endpoint=True,
#     )

#     with Live(console=console) as live:
#         eventsProcessed = 0
#         processedBatches = 0
#         startTime = time.perf_counter()
#         for batch in uproot.iterate(
#             file_and_tree, filter_name=used_branches, step_size="1 GB"
#         ):
#             if limitInputs is not None and eventsProcessed >= limitInputs:
#                 break
#             batch_scores = np.array(getattr(batch, scoreName))
#             # Figure out which scores are pure scores
#             batch_unprescaled_triggers = np.zeros(len(getattr(batch, scoreName)))
#             zeroBias_trigger = np.array(batch.L1_ZeroBias)
#             for unprescaled_trigger in unprescaledTriggers:
#                 batch_unprescaled_triggers += np.array(batch[unprescaled_trigger])
#             batch_pure_events = batch_unprescaled_triggers == 0
#             run_mask = np.isin(np.array(batch.run), goodRuns)

#             batch_pure_scores = list(
#                 np.array(getattr(batch, scoreName))[
#                     batch_pure_events & zeroBias_trigger & run_mask
#                 ]
#             )
#             batch_scores = batch_scores[zeroBias_trigger & run_mask]

#             scores += list(batch_scores)

#             if counts is None:
#                 counts, _ = np.histogram(
#                     scores,
#                     bins=pureFractionThresholds,
#                 )
#                 pureCounts, _ = np.histogram(
#                     batch_pure_scores, bins=pureFractionThresholds
#                 )
#             else:
#                 counts += np.histogram(scores, bins=pureFractionThresholds)[0]
#                 pureCounts += np.histogram(
#                     batch_pure_scores, bins=pureFractionThresholds
#                 )[0]

#             eventsProcessed += len(batch)
#             processedBatches += 1
#             currentTime = time.perf_counter()
#             live.update(
#                 f"""
#                 Processed batches: {processedBatches:5d}
#                 Processed events: {eventsProcessed:8d}
#                 Completion: {eventsProcessed / totalEvents:.2%}
#                 Current time: {currentTime - startTime:.3g}
#                 Average batch size {eventsProcessed / processedBatches:0.1f}
#               Average batch time: {(currentTime - startTime) / processedBatches:.4g}s
#                 """
#             )
#     scores = np.array(scores)
#     pureFractions = pureCounts / counts
#     pureFractionThresholds = (
#         pureFractionThresholds[:-1] + pureFractionThresholds[1:]
#     ) / 2.0
#     nonNaNEntries = ~np.isnan(pureFractions)
#     pureFractions = pureFractions[nonNaNEntries]
#     pureFractionThresholds = pureFractionThresholds[nonNaNEntries]
#     return scores, pureFractions, pureFractionThresholds


# def bootstrapScores(scores, nTrials=3000):
#     score_samples = []
#     for _ in track(
#         range(nTrials), description="Bootstrapping rate table", console=console
#     ):
#         sample = nprng.choice(scores, size=len(scores), replace=True)
#         score_samples.append(sample)
#     return np.array(score_samples)


# def makeRateTable(
#     scoreSamples,
#     denom,
#     thresholdLow=0.0,
#     thresholdHigh=256.0,
#     numThresholds=(256 * 4 + 1),
# ):
#     thresholds = np.linspace(thresholdLow, thresholdHigh, num=numThresholds)

#     # make the efficiencies
#     effSamples = {}
#     for threshold in track(
#         thresholds, description="Making efficiency per threshold", console=console
#     ):
#         effSample = []
#         for scoreSample in scoreSamples:
#             # we have to specify the denominator number
#             # because in the case of the pure scores, the length of the sample
#             # is not representative of the true denominator for the total rate
#             # i.e. can't compare pure above threshold to pure
#             # because the total rate we compare, 40 MHz, to is not just pure
#             eff = np.sum(scoreSample >= threshold) / denom
#             effSample.append(eff)
#         effSamples[threshold] = np.array(effSample)
#     rateTable = {}
#     rateTable["central_value"] = {}
#     rateTable["uncertainty"] = {}

#     for threshold in effSamples:
#         rates = utils.convertEffToRate(effSamples[threshold])
#         meanRate = np.mean(rates)
#         stdRate = np.std(rates)
#         rateTable["central_value"][threshold] = meanRate
#         rateTable["uncertainty"][threshold] = stdRate

#     return rateTable


def makeRateTableFromSketch(
    sketch_ensemble: list,
    thresholdLow: float = 0.0,
    thresholdHigh: float = 256.0,
    numThresholds: int = (256 * 4 + 1),
) -> dict:
    thresholds = np.linspace(
        thresholdLow,
        thresholdHigh,
        num=numThresholds,
    )

    rateTable = {}
    rateTable["central_value"] = {}
    rateTable["uncertainty"] = {}

    for threshold in thresholds:
        effs = 1.0 - np.array(
            [sketch.get_rank(threshold) for sketch in sketch_ensemble]
        )
        rates = utils.convertEffToRate(effs)

        meanRate = np.mean(rates)
        stdRate = np.std(rates)

        rateTable["central_value"][threshold] = meanRate
        rateTable["uncertainty"][threshold] = stdRate

    return rateTable


def writeRateTables(rateTable: dict, pureRateTable: dict, outputLocation: str) -> None:
    totalRateTable = {
        "overall": rateTable,
        "pure": pureRateTable,
    }

    with open(outputLocation, "w") as the_file:
        json.dump(totalRateTable, the_file, indent=3)


def makePureFractionModel(
    pureFractions: np.ndarray, pureThresholds: np.ndarray
) -> Pipeline:
    x = pureThresholds.reshape((-1, 1))
    y = pureFractions
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        random_state=123,
    )

    lengthScaleLow, lengthScaleHigh, lengthScaleMidpoint = utils.getLengthScales(
        x_train
    )

    console.log(
        f"""
        Using kernel parameters: low {lengthScaleLow:.2f},
        mid {lengthScaleMidpoint:.2f}
        high {lengthScaleHigh:.2f}
        """
    )
    kernel = (
        gpkernels.RBF(
            length_scale=lengthScaleMidpoint,
            length_scale_bounds=(lengthScaleLow, lengthScaleHigh),
        )
        + gpkernels.WhiteKernel()
    )
    model_pipeline = Pipeline(
        [
            ("standard_scaling", StandardScaler()),
            (
                "gaussian_process",
                GaussianProcessRegressor(
                    kernel=kernel,
                    alpha=y_train + 1e-6,  # pyright: ignore
                    n_restarts_optimizer=3,
                    random_state=123,
                ),
            ),
            # (
            #     'svr',
            #     SVR(),
            # )
        ]
    )
    model_pipeline.fit(
        x_train,
        y_train,
    )

    y_predict = model_pipeline.predict(x_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_predict))
    mae = mean_absolute_error(y_test, y_predict)
    console.log(f"Pure fraction model: RMSE: {rmse:0.3f}, MAE: {mae:0.3f}")
    return model_pipeline


# TODO this assumes that the only error here is the error in the rate itself
# which is not true, we have some error from the pure rate model itself
# but this is a first approximation
def makePureRates(rateTable: dict, pureFractionModel: Pipeline) -> dict:
    pureRateTable = {}
    pureRateTable["central_value"] = {}
    pureRateTable["uncertainty"] = {}
    for threshold in rateTable["central_value"]:
        overallRate = rateTable["central_value"][threshold]
        uncertainty = rateTable["uncertainty"][threshold]

        pureFrac, pureFracUncert = pureFractionModel.predict(
            np.array([threshold]).reshape((-1, 1)), return_std=True
        )
        # pureFrac = pureFractionModel.predict(np.array([threshold]).reshape((-1,1)))
        pureFrac = pureFrac[0]
        pureFracUncert = pureFracUncert[0]

        pureRate = pureFrac * overallRate
        pureRateUncert = pureFrac * uncertainty
        pureRateTable["central_value"][threshold] = pureRate
        pureRateTable["uncertainty"][threshold] = pureRateUncert
    return pureRateTable
