# Utilities for pinging OMS and getting the information we need to make corrections
import h5py
import numpy as np
from rich.console import Console

console = Console()


def makeThresholdArray(threshold: float, nRates: int) -> np.ndarray:
    return np.array([threshold for _ in range(nRates)])


def writeOutputFile(
    triggerThresholds: dict, triggerRates: dict, outputDir: str
) -> None:
    with h5py.File(f"{outputDir}/onlineRates.h5", "w") as the_file:
        for triggerName in triggerThresholds:
            the_file.create_dataset(
                f"{triggerName}_thresholds", data=triggerThresholds[triggerName]
            )
            the_file.create_dataset(
                f"{triggerName}_rates",
                data=triggerRates[triggerName],
            )
