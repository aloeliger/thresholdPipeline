import json

import h5py
import joblib
import numpy as np
import yaml
from rich.console import Console
from sklearn.model_selection import train_test_split

import src.onlineModeling as om

console = Console()


def main(params):
    triggers = list(params["onlineCorrections"]["cicadaTriggers"].keys())
    console.log(f"All triggers: {triggers}")
    thresholds = []
    rates = []
    with h5py.File("data/onlineRates.h5") as theFile:
        for trigger in triggers:
            thresholds_trigger = np.array(theFile[f"{trigger}_thresholds"])
            rates_trigger = np.array(theFile[f"{trigger}_rates"])
            thresholds = np.concatenate([thresholds, thresholds_trigger], axis=0)
            rates = np.concatenate([rates, rates_trigger], axis=0)
    thresholds = np.array(thresholds)
    rates = np.array(rates)
    console.log(thresholds.shape)
    console.log(rates.shape)

    # Rate model correction model

    console.log("Making rate model correction model")
    rate_model = joblib.load("data/overall_rate_model.joblib")
    rate_model_predictions = rate_model.predict(thresholds.reshape((-1, 1)))
    correction_factor_model = rates / rate_model_predictions

    x_train, x_test, y_train, y_test = train_test_split(
        thresholds, correction_factor_model, random_state=123, test_size=0.2
    )

    correction_factor_model = om.scanBestModel(x_train, y_train)

    console.log("Saving rate model correction model")
    joblib.dump(correction_factor_model, "data/rate_model_correction_model.joblib")

    console.log("Making rate model correction model evaluation plot")
    om.makeModelEvaluationPlot(
        correction_factor_model,
        x_test,
        y_test,
        outputName="data/rateModelCorrectionModel_evaluation",
    )

    # Rate table correction model
    console.log("Making rate table correction model")
    with open("data/rateTable.json") as theFile:
        rate_table = json.load(theFile)

    overallRateTable = rate_table["overall"]["central_value"]
    rate_table_predictions = []
    for x in thresholds:
        rate_table_predictions.append(overallRateTable[str(x)])
    rate_table_predictions = np.array(rate_table_predictions)

    correction_factor_table = rates / rate_table_predictions

    x_train, x_test, y_train, y_test = train_test_split(
        thresholds, correction_factor_table, random_state=123, test_size=0.2
    )

    correction_factor_model = om.scanBestModel(x_train, y_train)

    console.log("Saving rate model correction model")
    joblib.dump(correction_factor_model, "data/rate_table_correction_model.joblib")

    console.log("Making rate table correction model evaluation plot")
    om.makeModelEvaluationPlot(
        correction_factor_model,
        x_test,
        y_test,
        outputName="data/rateTableCorrectionModel_evaluation",
    )


if __name__ == "__main__":
    with open("params.yaml") as theFile:
        params = yaml.safe_load(theFile)
    main(params)
