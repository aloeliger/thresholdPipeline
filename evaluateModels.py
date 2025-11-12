import joblib
import os
import subprocess
import mlflow
import json
import yaml
import src.modeling as modeling
from sklearn.model_selection import train_test_split
import numpy as np
from rich.console import Console

console = Console()

def evaluateModel(x, y, model, epsilon=0.001):
    modelPredictions = model.predict(x.reshape((-1, 1)))
    #Do an approximate mean absolute percentage error
    diffs = np.abs(modelPredictions - y)
    fracs = diffs/np.maximum(y, 0.001)
    mean_fracs = np.mean(fracs)
    percentage_error = mean_fracs*100.0
    return percentage_error

def main(params):
    exp_name = os.getenv("DVC_EXP_NAME", "manual_run")
    with mlflow.start_run(run_name=exp_name) as run:
        overall_model = joblib.load('data/overall_rate_model.joblib')
        pure_model = joblib.load('data/pure_rate_model.joblib')
        
        #log these models
        commit_hash = subprocess.getoutput('git rev-parse HEAD')
        mlflow.set_tag("git_commit", commit_hash)

    
        mlflow.set_tag("dvc_experiment", exp_name)

        mlflow.log_artifact('data/overall_rate_model.joblib')
        mlflow.log_artifact('data/pure_rate_model.joblib')
        mlflow.log_params(params)

        #get data, and evaluate the models
        with open('data/rateTable.json') as theFile:
            rateTables = json.load(theFile)

        rateTable = rateTables['overall']
        pureRateTable = rateTables['pure']

        overallThresholds, overallRates, overallUncertainties = modeling.loadTrainingData(rateTable)
        pureThresholds, pureRates, pureUncertainties = modeling.loadTrainingData(rateTable)

        train_overall_x, test_overall_x, train_overall_y, test_overall_y, train_overall_uncertainties, test_overall_uncertainties = train_test_split(
            overallThresholds,
            overallRates,
            overallUncertainties,
            random_state=42
        )

        train_pure_x, test_pure_x, train_pure_y, test_pure_y, train_pure_uncertainties, test_pure_uncertainties = train_test_split(
            pureThresholds,
            pureRates,
            pureUncertainties,
            random_state=42
        )
        
        overall_percentage_accuracy = evaluateModel(
            test_overall_x,
            test_overall_y,
            overall_model,
            epsilon=params["percentageErrorEpsilon"]
        )
        
        console.log(f'Overall percentage error: {overall_percentage_accuracy}')
        
        pure_percentage_accuracy = evaluateModel(
            test_pure_x,
            test_pure_y,
            pure_model,
            epsilon = params["percentageErrorEpsilon"]
        )
        
        console.log(f'Pure percentage error: {pure_percentage_accuracy}')
        
        mlflow.log_metric("approx_overall_percent_error", overall_percentage_accuracy)
        mlflow.log_metric("approx_pure_percent_error", pure_percentage_accuracy)

if __name__ == '__main__':
    with open('params.yaml', 'r') as the_file:
        params = yaml.safe_load(the_file)

    main(params)
