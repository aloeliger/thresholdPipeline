#!/usr/bin/env python3
import numpy as np
import sklearn
import sklearn.gaussian_process
import sklearn.gaussian_process.kernels
import sklearn.pipeline
import sklearn.preprocessing

from . import utils


def loadTrainingData(rateTable: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    thresholds = None
    rates = None
    uncertainties = None

    centralRates = rateTable["central_value"]

    thresholds = np.array([float(x) for x in list(centralRates.keys())])
    rates = np.array([float(x) for x in list(centralRates.values())])
    uncertainties = np.array(
        [float(x) for x in list(rateTable["uncertainty"].values())]
    )

    return thresholds, rates, uncertainties


def trainModel(
    x: np.ndarray,
    y: np.ndarray,
    uncertainties: np.ndarray,
    kernelLengthScaleLow: float = 1e-1,
    kernelLengthScaleHigh: float = 10.0,
) -> sklearn.pipeline.Pipeline:
    x = x.reshape((-1, 1))

    thresholdLow, thresholdHigh, thresholdMidPoint = utils.getLengthScales(x)

    gp_kernel = (
        1
        * sklearn.gaussian_process.kernels.RBF(
            length_scale=thresholdMidPoint,
            length_scale_bounds=(thresholdLow, thresholdHigh),
        )
        + sklearn.gaussian_process.kernels.WhiteKernel()
    )
    gp_pipeline = sklearn.pipeline.Pipeline(
        [
            ("standard_scaling", sklearn.preprocessing.StandardScaler()),
            (
                "gaussian_process",
                sklearn.gaussian_process.GaussianProcessRegressor(
                    kernel=gp_kernel,
                    alpha=(uncertainties**2) + 1e-6,  # pyright: ignore
                    n_restarts_optimizer=3,
                    normalize_y=True,
                    random_state=123,
                ),
            ),
        ]
    )

    gp_pipeline.fit(x, y)
    return gp_pipeline
