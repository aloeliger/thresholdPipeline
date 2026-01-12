import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from rich.console import Console
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

console = Console()


def getRateDriftModel(alpha=1.0):
    thePipeline = Pipeline(
        [
            ("Polynomial", PolynomialFeatures(degree=3)),
            ("Scaling", StandardScaler()),
            # ("Percentile", SelectPercentile(percentile=50, score_func=f_regression)),
            ("Ridge", Ridge(alpha=alpha)),
            # ("GPR", GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3))
        ]
    )
    return thePipeline


def scanBestModel(x, y):
    param_grid = {
        "Polynomial__degree": [1, 2, 3, 4, 5, 6],
        "Ridge__alpha": [0.1, 0.5, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0],
        # "Percentile__percentile": [
        #     50,
        #     60,
        #     70,
        #     80,
        #     90,
        # ],
    }

    estimator = getRateDriftModel()

    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
    )

    grid_search.fit(x, y)

    console.log(f"Best parameter: {grid_search.best_params_}")
    console.log(f"Best Score (MSE): {grid_search.best_score_}")
    best_model = grid_search.best_estimator_
    return best_model


def makeRateDriftPlot(x, y, model, thresholds, outputName):
    hep.style.use("CMS")
    hep.cms.label("Preliminary", data=True, fontsize=11)
    possibleThresholds = np.unique(thresholds)
    possibleThresholds.sort()
    # console.print(x.shape)
    # console.print(y.shape)
    for index, threshold in enumerate(possibleThresholds):
        x_indices = np.where(thresholds == threshold)[0]
        # console.print(x_indices)
        x_for_prediction = x[x_indices]

        y_for_plot = y[x_indices]
        # console.print(x_for_prediction.shape)
        # console.print(y_for_plot.shape)

        model_rate = x_for_prediction[0, 1]
        model_last_run = np.max(x_for_prediction[:, 0])
        model_first_run = np.min(x_for_prediction[:, 0])
        model_linspace = np.linspace(model_first_run, model_last_run, 1000)
        model_inputs = np.stack([model_linspace, np.repeat(model_rate, 1000)], axis=1)

        model_predictions = model.predict(model_inputs)

        # narrow x down to just relative runs
        x_for_plot = x_for_prediction[:, 0]

        plt.plot(
            x_for_plot,
            y_for_plot,
            marker="o",
            linestyle="",
            label=f"Measured Rate Drift, Threshold: {threshold:.2f}",
        )
        plt.plot(
            model_linspace,
            model_predictions,
            linestyle="-",
            label="Rate drift model",
        )

        plt.ylabel("Relative Rate Ratio")
        plt.xlabel("Relative Run from start")
        plt.legend(loc="upper left")
        plt.tight_layout()
        full_name = f"{outputName}_{index}"
        plt.savefig(f"{full_name}.png", bbox_inches="tight")
        plt.savefig(f"{full_name}.pdf", bbox_inches="tight")
        plt.clf()
