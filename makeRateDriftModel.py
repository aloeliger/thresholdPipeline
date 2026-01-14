import h5py
import joblib
import numpy as np
import yaml
from rich.console import Console
from sklearn.model_selection import train_test_split

import src.rateDriftModel as rdm

console = Console()


def main(params):
    # Load all of our data
    with h5py.File("data/rateDriftFile.h5") as theFile:
        data = np.array(theFile["rateDriftData"])
        x = data[:, 4:5]
        x = np.concatenate([x, data[:, 1:2]], axis=1)
        y = data[:, 2:3]
        thresholds = data[:, 3:4]

    train_x, test_x, train_y, test_y, train_thresholds, test_thresholds = (
        train_test_split(
            x,
            y,
            thresholds,
            random_state=123,
            test_size=0.3,
        )
    )
    console.log(np.mean(train_y))
    console.log(np.mean(test_y))

    # Scan for the best model
    console.log("Making best model of drift")
    best_model = rdm.scanBestModel(train_x, train_y)

    console.log("Saving drift model")
    joblib.dump(best_model, "data/rateDriftModel.joblib")

    console.log("Making plots of rate drift model")
    # console.log(test_x)
    # console.log(test_y)
    # console.log(test_thresholds)
    rdm.makeRateDriftPlot(
        test_x,
        test_y,
        best_model,
        test_thresholds,
        outputName="data/rateDriftModelPlot",
    )


if __name__ == "__main__":
    with open("params.yaml") as theFile:
        params = yaml.safe_load(theFile)

    main(params)
