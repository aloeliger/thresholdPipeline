import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import uproot
from rich.console import Console
from rich.live import Live
from rich.progress import track
from sklearn.metrics import confusion_matrix, roc_curve

console = Console()


def getInputs(
    fileList,
    goodRuns,
    scoreName,
    limitInputs,
):
    fileAndTree = [x + ":Events" for x in fileList]
    branchesToLoad = ["run", scoreName, "L1_ZeroBias"]

    def usedBranches(x):
        return x in branchesToLoad

    all_scores = []
    with Live(console=console) as live:
        eventsProcessed = 0
        processedBatches = 0
        for batch in uproot.iterate(fileAndTree, filter_name=usedBranches):
            if limitInputs is not None and eventsProcessed >= limitInputs:
                break

            scores = np.array(getattr(batch, scoreName))
            if goodRuns is not None:  # Use this to get data events properly
                zeroBias_trigger = np.array(batch.L1_ZeroBias)  # pyright: ignore
                run_mask = np.isin(np.array(batch.run), goodRuns)  # pyright: ignore
                scores = scores[zeroBias_trigger & run_mask]

            all_scores.append(scores)

            eventsProcessed += len(scores)
            processedBatches += 1
            live.update(
                f"""
                Processed batches: {processedBatches:5d}
                Processed events: {eventsProcessed:8d}
                """
            )
    all_scores = np.concatenate(all_scores, axis=0)
    return all_scores


def getInformedness(backgroundScores, signalScores, threshold):
    y_true = np.concatenate(
        [
            np.zeros((backgroundScores.shape[0],)),
            np.ones((signalScores.shape[0],)),
        ],
        axis=0,
    )

    y_pred = np.concatenate(
        [
            np.where(backgroundScores > threshold, 1, 0),
            np.where(signalScores > threshold, 1, 0),
            # backgroundScores[backgroundScores>threshold].astype(np.int),
            # signalScores[signalScores>threshold].astype(np.int),
        ],
        axis=0,
    )

    # print(y_true.shape)
    # print(y_pred.shape)

    cfm = confusion_matrix(y_true, y_pred)

    tnr = cfm[0][0] / (cfm[0][0] + cfm[0][1])
    tpr = cfm[1][1] / (cfm[1][1] + cfm[1][0])

    informedness = tnr + tpr - 1.0
    return informedness


def getMaxInformedness(backgroundScores, signalScores, fprs, tprs, thresholds):
    bestIndex = 0
    maxThreshold = 0.0
    maxInformedness = -9999.0
    for index, threshold in track(
        enumerate(thresholds), description="Making informedness"
    ):
        informedness = getInformedness(backgroundScores, signalScores, threshold)
        if informedness > maxInformedness:
            bestIndex = index
            maxThreshold = threshold
            maxInformedness = informedness

    maxFpr = fprs[bestIndex]
    maxTpr = tprs[bestIndex]
    return maxInformedness, maxThreshold, maxFpr, maxTpr


def makeInformednessPlot(
    backgroundScores,
    signalScores,
    rates,
    thresholds,
    signalName,
    outputName,
):
    informednesses = []
    for threshold in track(thresholds):
        informedness = getInformedness(backgroundScores, signalScores, threshold)
        informednesses.append(informedness)

    hep.style.use("CMS")
    hep.cms.label("Preliminary", data=True, fontsize=11)

    plt.plot(rates, informednesses, label=f"{signalName}")

    plt.xlabel("Overall Trigger Rate [kHz]")
    plt.ylabel("Informedness")

    plt.xscale("log")
    plt.xlim(0.1, 10000)
    plt.ylim(-1.0, 1.0)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{outputName}.png", bbox_inches="tight")
    plt.savefig(f"{outputName}.pdf", bbox_inches="tight")

    plt.close()


def getROCInfo(signalScores, backgroundScores):
    y_true = np.concatenate(
        [
            np.ones(len(signalScores)),
            np.zeros(len(backgroundScores)),
        ],
        axis=0,
    )
    y_pred = np.concatenate(
        [signalScores, backgroundScores],
    )

    fpr, tpr, threshold = roc_curve(y_true, y_pred)
    return fpr, tpr, threshold


def makeInformednessROC(
    rates, tpr, maxInformednessRate, maxInformednessTPR, signalSampleName, outputName
):
    hep.style.use("CMS")
    hep.cms.label("Preliminary", data=True, fontsize=11)

    plt.plot(rates, tpr, label=signalSampleName)
    plt.plot(
        [
            maxInformednessRate,
        ],
        [
            maxInformednessTPR,
        ],
        marker="o",
        linestyle="",
    )
    plt.xlabel("Overall Trigger Rate [kHz]")
    plt.ylabel("Fraction Signal Acceptance")

    plt.xscale("log")
    plt.xlim(0.1, 10000)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{outputName}.png", bbox_inches="tight")
    plt.savefig(f"{outputName}.pdf", bbox_inches="tight")

    plt.close()
