#!/usr/bin/env python3
import numpy as np
import json
import src.modeling as modeling
import joblib
import yaml
import sklearn

def main(params):
    with open('data/rateTable.json') as theFile:
        rateTables = json.load(theFile)

    rateTable = rateTables['overall']
    pureRateTable = rateTables['pure']

    overallThresholds, overallRates, overallUncertainties = modeling.loadTrainingData(rateTable)
    pureThresholds, pureRates, pureUncertainties = modeling.loadTrainingData(rateTable)

    train_overall_x, test_overall_x, train_overall_y, test_overall_y, train_overall_uncertainties, test_overall_uncertainties = sklearn.model_selection.train_test_split(
        overallThresholds,
        overallRates,
        overallUncertainties,
        random_state=42
    )

    train_pure_x, test_pure_x, train_pure_y, test_pure_y, train_pure_uncertainties, test_pure_uncertainties = sklearn.model_selection.train_test_split(
        pureThresholds,
        pureRates,
        pureUncertainties,
        random_state=42
    )

    overall_model = modeling.trainModel(
        train_overall_x,
        train_overall_y,
        train_overall_uncertainties,
        kernelLengthScaleLow = params['kernelLengthScaleLow'],
        kernelLengthScaleHigh = params['kernelLengthScaleHigh'],
    )
    pure_model = modeling.trainModel(
        train_pure_x,
        train_pure_y,
        train_pure_uncertainties,
        kernelLengthScaleLow = params['kernelLengthScaleLow'],
        kernelLengthScaleHigh = params['kernelLengthScaleHigh'],
    )

    joblib.dump(overall_model, 'data/overall_rate_model.joblib')
    joblib.dump(pure_model, 'data/pure_rate_model.joblib')

if __name__ == '__main__':
    with open('params.yaml', 'r') as the_file:
        params = yaml.safe_load(the_file)

    main(params)
