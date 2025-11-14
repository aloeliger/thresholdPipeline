#!/usr/bin/env python3
import sklearn
import sklearn.gaussian_process
import sklearn.gaussian_process.kernels
import sklearn.pipeline
import numpy as np

def loadTrainingData(rateTable):
    thresholds = None
    rates = None
    uncertainties = None

    centralRates = rateTable['central_value']
    
    thresholds = np.array([float(x) for x in list(centralRates.keys())])
    rates = np.array([float(x) for x in list(centralRates.values())])
    uncertainties = np.array([float(x) for x in list(rateTable['uncertainty'].values())])

    return thresholds, rates, uncertainties

def trainModel(x, y, uncertainties, kernelLengthScaleLow=1e-1, kernelLengthScaleHigh=10.0):
    x = x.reshape((-1, 1))
    x_sorted = np.sort(x)

    thresholdDelta = x_sorted[1:]-x_sorted[:-1]
    thresholdLow = np.min(thresholdDelta)
    thresholdHigh = np.max(thresholdDelta)
    thresholdMidPoint = (thresholdLow+thresholdHigh)/2.0
    
    gp_kernel = 1 * sklearn.gaussian_process.kernels.RBF(length_scale=thresholdMidPoint, length_scale_bounds=(thresholdLow, thresholdHigh))+sklearn.gaussian_process.kernels.WhiteKernel()
    gp_pipeline = sklearn.pipeline.Pipeline(
        [
            (
                'standard_scaling',
                sklearn.preprocessing.StandardScaler()
            ),
            (
                'gaussian_process',
                sklearn.gaussian_process.GaussianProcessRegressor(
                    kernel=gp_kernel,
                    alpha = (uncertainties**2)+1e-6,
                    n_restarts_optimizer=3,
                    normalize_y=True,
                    random_state=123,
                )
            )
        ]
    )

    gp_pipeline.fit(x, y)
    return gp_pipeline
