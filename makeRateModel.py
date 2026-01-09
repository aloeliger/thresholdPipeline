#!/usr/bin/env python3
import json

import joblib
import numpy as np
import yaml
from rich.console import Console
from sklearn.model_selection import train_test_split

import src.modeling as modeling

console = Console()


def main(params):
    with open("data/rateTable.json") as theFile:
        rateTables = json.load(theFile)

    rateTable = rateTables["overall"]
    pureRateTable = rateTables["pure"]

    overallThresholds, overallRates, overallUncertainties = modeling.loadTrainingData(
        rateTable
    )
    pureThresholds, pureRates, pureUncertainties = modeling.loadTrainingData(
        pureRateTable
    )

    (
        train_overall_x,
        test_overall_x,
        train_overall_y,
        test_overall_y,
        train_overall_uncertainties,
        test_overall_uncertainties,
    ) = train_test_split(
        overallThresholds,
        overallRates,
        overallUncertainties,
        random_state=42,
        test_size=params["testSize"],
    )

    (
        train_pure_x,
        test_pure_x,
        train_pure_y,
        test_pure_y,
        train_pure_uncertainties,
        test_pure_uncertainties,
    ) = train_test_split(
        pureThresholds,
        pureRates,
        pureUncertainties,
        random_state=42,
        test_size=params["testSize"],
    )

    # console.log(train_overall_x)
    # console.log(train_overall_y)
    # console.log(train_overall_uncertainties)

    overall_model = modeling.trainModel(
        np.array(train_overall_x),
        np.array(train_overall_y),
        np.array(train_overall_uncertainties),
        # np.array(overallThresholds),
        # np.array(overallRates),
        # np.array(overallUncertainties)
    )
    pure_model = modeling.trainModel(
        np.array(train_pure_x),
        np.array(train_pure_y),
        np.array(train_pure_uncertainties),
    )

    joblib.dump(overall_model, "data/overall_rate_model.joblib")
    joblib.dump(pure_model, "data/pure_rate_model.joblib")


if __name__ == "__main__":
    with open("params.yaml") as the_file:
        params = yaml.safe_load(the_file)

    main(params)
