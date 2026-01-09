import matplotlib.pyplot as plt
import mplhep as hep
from rich.console import Console
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

console = Console()


def getOnlineCorrectionModel(alpha=1.0):
    thePipeline = Pipeline(
        [("Scaling", StandardScaler()), ("Ridge", Ridge(alpha=alpha))]
    )
    return thePipeline


def scanBestModel(x, y):
    param_grid = {"Ridge__alpha": [0.1, 0.5, 1.0, 5.0, 10.0]}

    estimator = getOnlineCorrectionModel()

    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
    )

    grid_search.fit(x.reshape((-1, 1)), y.reshape((-1, 1)))

    console.log(f"Best parameter: {grid_search.best_params_}")
    console.log(f"Best Score (MSE): {grid_search.best_score_}")
    best_model = grid_search.best_estimator_
    return best_model


def makeModelEvaluationPlot(model, x, y, outputName):
    hep.style.use("CMS")
    hep.cms.label("Preliminary", data=True, fontsize=11)

    model_predictions = model.predict(x.reshape((-1, 1)))

    console.log(f"{model_predictions.shape}, {x.shape}, {y.shape}")

    plt.plot(x, model_predictions, linestyle="-", label="Correction factor model")

    plt.plot(x, y, marker="o", linestyle="", label="Measured points from run")

    plt.ylabel("Correction factor")
    plt.xlabel("CICADA Threshold")
    plt.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(f"{outputName}.png", bbox_inches="tight")

    plt.savefig(f"{outputName}.pdf", bbox_inches="tight")

    plt.clf()
