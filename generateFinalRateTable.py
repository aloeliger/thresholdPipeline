import json

import joblib
import numpy as np
import yaml
from rich.console import Console

console = Console()


def main(params):
    #
    # Let's get the original rate table
    #

    console.log("Getting original rate table")
    with open("data/rateTable.json") as theFile:
        original_table = json.load(theFile)
    full_rate_table = {}
    full_rate_table["rate_table_uncorrected"] = original_table
    thresholds = np.array(
        [float(x) for x in original_table["overall"]["central_value"].keys()]
    )

    #
    # Make the rate model/pure rate model table
    #

    console.log("Getting model based rate table")
    overallRateModel = joblib.load("data/overall_rate_model.joblib")
    pureRateModel = joblib.load("data/pure_rate_model.joblib")
    oRateModelPredictions, oRateModelUncerts = overallRateModel.predict(
        thresholds.reshape((-1, 1)), return_std=True
    )
    pRateModelPredictions, pRateModelUncerts = pureRateModel.predict(
        thresholds.reshape((-1, 1)), return_std=True
    )

    strThresholds = [str(x) for x in thresholds]

    oRateModelRateDict = dict(zip(strThresholds, oRateModelPredictions))
    oRateModelUncertDict = dict(zip(strThresholds, oRateModelUncerts))
    pRateModelRateDict = dict(zip(strThresholds, pRateModelPredictions))
    pRateModelUncertDict = dict(zip(strThresholds, pRateModelUncerts))

    model_table = {
        "overall": {
            "central_value": oRateModelRateDict,
            "uncertainty": oRateModelUncertDict,
        },
        "pure": {
            "central_value": pRateModelRateDict,
            "uncertainty": pRateModelUncertDict,
        },
    }

    full_rate_table["model_table_uncorrected"] = model_table

    #
    # Online Correction factor for rate table
    #

    console.log("Getting correction factor altered rate table")

    rateTableCorrectionModel = joblib.load("data/rate_table_correction_model.joblib")
    rateTableCorrectionFactors = rateTableCorrectionModel.predict(
        thresholds.reshape((-1, 1))
    ).reshape((-1,))
    oRateTableRates = np.array(
        [float(x) for x in original_table["overall"]["central_value"].values()]
    )
    pRateTableRates = np.array(
        [float(x) for x in original_table["pure"]["central_value"].values()]
    )
    assert len(rateTableCorrectionFactors) == len(oRateTableRates)
    assert len(rateTableCorrectionFactors) == len(pRateTableRates)
    assert rateTableCorrectionFactors.shape == oRateTableRates.shape
    assert rateTableCorrectionFactors.shape == pRateTableRates.shape
    oRateTableCorrected = rateTableCorrectionFactors * oRateTableRates
    pRateTableCorrected = rateTableCorrectionFactors * pRateTableRates

    oRateTableCorrectedDict = dict(zip(strThresholds, oRateTableCorrected))
    pRateTableCorrectedDict = dict(zip(strThresholds, pRateTableCorrected))

    correctedRateTableDict = {
        "overall": {"central_value": oRateTableCorrectedDict},
        "pure": {"central_value": pRateTableCorrectedDict},
    }
    full_rate_table["rate_table_corrected"] = correctedRateTableDict

    #
    # Online Correction Factor for rate models
    #
    console.log("Getting correction factor altered rate model table")

    rateModelCorrectionModel = joblib.load("data/rate_model_correction_model.joblib")
    rateModelCorrectionFactors = rateModelCorrectionModel.predict(
        thresholds.reshape((-1, 1))
    ).reshape((-1,))
    oRateModelCorrected = rateModelCorrectionFactors * oRateModelPredictions
    pRateModelCorrected = rateModelCorrectionFactors * pRateModelPredictions

    oRateModelCorrectedDict = dict(zip(strThresholds, oRateModelCorrected))
    pRateModelCorrectedDict = dict(zip(strThresholds, pRateModelCorrected))

    correctedRateModelDict = {
        "overall": {"central_value": oRateModelCorrectedDict},
        "pure": {"central_value": pRateModelCorrectedDict},
    }
    full_rate_table["rate_model_corrected"] = correctedRateModelDict

    #
    # Make rate tables for the future rates from the rate table
    #

    console.log("Loading time based correction model")
    timeCorrection = joblib.load("data/rateDriftModel.joblib")

    # Prepare the original table inputs, which is (days, original rates)
    # We expect to be running for about 90 days before the run stops
    # or menu changes
    daysInputs = np.repeat(
        [
            90,
        ],
        len(oRateTableCorrected),
    )
    correctionModelInputs = np.stack([daysInputs, oRateTableCorrected], axis=1)
    driftCorrectionFactors = timeCorrection.predict(correctionModelInputs).reshape(
        (-1,)
    )

    dcRateTableOverallRates = oRateTableCorrected * driftCorrectionFactors
    dcRateTablePureRates = pRateTableCorrected * driftCorrectionFactors

    dcoRateTableCorrectedDict = dict(zip(strThresholds, dcRateTableOverallRates))
    dcpRateTableCorrectedDict = dict(zip(strThresholds, dcRateTablePureRates))

    driftRateTableDict = {
        "overall": {"central_value": dcoRateTableCorrectedDict},
        "pure": {"central_value": dcpRateTableCorrectedDict},
    }
    full_rate_table["rate_table_w_90_day_correction"] = driftRateTableDict

    #
    # Make rate tables for the future rates from the rate model
    #

    correctionModelInputs = np.stack([daysInputs, oRateModelCorrected], axis=1)
    driftCorrectionFactors = timeCorrection.predict(correctionModelInputs).reshape(
        (-1,)
    )

    dcRateModelOverallRates = oRateModelCorrected * driftCorrectionFactors
    dcRateModelPureRates = pRateModelCorrected * driftCorrectionFactors

    dcoRateModelCorrectedDict = dict(zip(strThresholds, dcRateModelOverallRates))
    dcpRateModelCorrectedDict = dict(zip(strThresholds, dcRateModelPureRates))

    driftRateModelDict = {
        "overall": {"central_value": dcoRateModelCorrectedDict},
        "pure": {"central_value": dcpRateModelCorrectedDict},
    }
    full_rate_table["rate_model_w_90_day_correction"] = driftRateModelDict

    #
    # Final Rate Table
    #

    console.log("Writing final table")

    with open("data/final_rate_table.json", "w") as theFile:
        json.dump(full_rate_table, theFile, indent=3)


if __name__ == "__main__":
    with open("params.yaml") as theFile:
        params = yaml.safe_load(theFile)

    main(params)
