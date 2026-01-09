#!/usr/bin/env python3
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import sklearn
import sklearn.gaussian_process
import sklearn.gaussian_process.kernels
import sklearn.pipeline
import sklearn.preprocessing


def getLengthScales(thresholds):
    sorted_thresholds = np.sort(np.unique(thresholds))
    threshold_deltas = sorted_thresholds[1:] - sorted_thresholds[:-1]
    lengthScaleLow = np.min(threshold_deltas)
    lengthScaleHigh = np.max(threshold_deltas)
    lengthScaleMidpoint = (lengthScaleLow + lengthScaleHigh) / 2.0
    return lengthScaleLow, lengthScaleHigh, lengthScaleMidpoint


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
    kernelLengthScaleLow: float = 1e-2,
    kernelLengthScaleHigh: float = 100.0,
) -> sklearn.pipeline.Pipeline:
    x = x.reshape((-1, 1))

    # thresholdLow, thresholdHigh, thresholdMidPoint = getLengthScales(x)
    thresholdLow = kernelLengthScaleLow
    thresholdHigh = kernelLengthScaleHigh
    thresholdMidPoint = (thresholdLow + thresholdHigh) / 2.0

    gp_kernel = (
        sklearn.gaussian_process.kernels.ConstantKernel()
        * sklearn.gaussian_process.kernels.RBF(
            length_scale=thresholdMidPoint,
            length_scale_bounds=(thresholdLow, thresholdHigh),
        )
        # + sklearn.gaussian_process.kernels.WhiteKernel()
    )
    gp_pipeline = sklearn.pipeline.Pipeline(
        [
            ("standard_scaling", sklearn.preprocessing.StandardScaler()),
            (
                "gaussian_process",
                sklearn.gaussian_process.GaussianProcessRegressor(
                    kernel=gp_kernel,
                    alpha=(uncertainties**2) + 1e-6,  # pyright: ignore
                    # alpha = 1e-6,
                    n_restarts_optimizer=5,
                    # normalize_y=True,
                    random_state=123,
                ),
            ),
        ]
    )

    gp_pipeline.fit(x, y)
    return gp_pipeline


def makeRatePlot(rateTable, rateModel, output_name):
    thresholds = np.array([float(x) for x in dict(rateTable["central_value"]).keys()])
    tableValues = np.array(
        [rateTable["central_value"][x] for x in rateTable["central_value"]]
    )
    tableUncerts = np.array(
        [rateTable["uncertainty"][x] for x in rateTable["uncertainty"]]
    )

    rateModelValues, rateModelUncerts = rateModel.predict(
        thresholds.reshape((-1, 1)), return_std=True
    )

    hep.style.use("CMS")
    hep.cms.label("Preliminary", data=True, fontsize=11)

    plt.plot(thresholds, tableValues, label="Rate table predicted values")

    plt.fill_between(
        thresholds,
        tableValues - tableUncerts,
        tableValues + tableUncerts,
        alpha=0.5,
        label="Table value uncertainties",
    )

    plt.plot(
        thresholds,
        rateModelValues,
        label="Fit rate model predictions",
        linestyle="--",
    )

    plt.fill_between(
        thresholds,
        rateModelValues - rateModelUncerts,
        rateModelValues + rateModelUncerts,
        alpha=0.5,
        label="Rate model uncertainties",
    )

    plt.yscale("log")
    plt.ylabel("Rate (kHz)")
    plt.xlabel("CICADA Threshold")
    plt.ylim(1e-2, 1e2)
    plt.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(
        f"{output_name}.png",
        bbox_inches="tight",
    )

    plt.savefig(
        f"{output_name}.pdf",
        bbox_inches="tight",
    )

    plt.clf()
