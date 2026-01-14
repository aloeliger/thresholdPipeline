import yaml
from rich.console import Console

import src.informednessEstimates as ie
import src.utils as util

console = Console()


def main(params):
    # Step 1, get background scores and signal scores
    console.log("Building data file list")
    dataFileList = util.buildFileList(params["files_path"])
    signalFileLists = {}
    console.log("Building signal file list")
    for signalSampleName in params["informednessEstimates"]["signalSamples"]:
        console.log(f"\t{signalSampleName}")
        signalFileLists[signalSampleName] = util.buildFileList(
            params["informednessEstimates"]["signalSamples"][signalSampleName]
        )

    console.log("Getting data scores")
    dataScores = ie.getInputs(
        fileList=dataFileList,
        goodRuns=params["goodRuns"],
        scoreName=params["score_name"],
        limitInputs=params["informednessEstimates"]["limitInputs"],
    )
    console.log(dataScores.shape)
    console.log("Getting signal scores")
    signalScores = {}
    for signalSampleName in signalFileLists:
        console.log(f"\t{signalSampleName}")
        signalScores[signalSampleName] = ie.getInputs(
            fileList=signalFileLists[signalSampleName],
            goodRuns=None,
            scoreName=params["score_name"],
            limitInputs=params["informednessEstimates"]["limitInputs"],
        )

    # Now  we do all the steps on each signal sample
    console.log("Getting informedness estimates")
    for signalName in signalScores:
        console.log(f"{signalName} Informedness...")
        # Step 2, get the maximum informedness per signal sample
        # First, we need ROC plot info
        fpr, tpr, threshold = ie.getROCInfo(signalScores[signalName], dataScores)
        # informednessInfo = ie.getMaxInformedness(
        #     dataScores,
        #     signalScores[signalName],
        #     fprs=fpr,
        #     tprs=tpr,
        #     thresholds=threshold,
        # )

        informednessInfo = ie.getMaxInformedness(fpr, tpr, threshold)
        maxInformedness = informednessInfo[0]
        maxThreshold = informednessInfo[1]
        maxFpr = informednessInfo[2]
        maxInformednessRate = util.convertEffToRate(maxFpr)
        maxTpr = informednessInfo[3]

        informedness = tpr - fpr

        # Step 3, Let's make a report about the maximum informedness
        console.log(f"maxInformedness {maxInformedness}")
        console.log(f"maxThreshold {maxThreshold}")
        console.log(f"maxFPR: {maxFpr}")
        console.log(f"Rate at maximum informedness: {maxInformednessRate}")
        console.log(f"maxTPR: {maxTpr}")

        # Step 4, Let's make roc plots per sample,
        # and put a dot where the maximum informedness is
        rates = util.convertEffToRate(fpr)
        ie.makeInformednessPlot(
            informedness,
            rates,
            threshold,
            signalName,
            outputName=f"data/{signalName}_informedness",
        )
        ie.makeInformednessROC(
            rates,
            tpr,
            maxInformednessRate,
            maxTpr,
            signalName,
            outputName=f"data/{signalName}_informedness_ROC",
        )
    console.log("Done!")


if __name__ == "__main__":
    with open("params.yaml") as theFile:
        params = yaml.safe_load(theFile)
    main(params)
