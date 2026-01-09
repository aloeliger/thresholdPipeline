# Utilities for pinging OMS and getting the information we need to make corrections
import h5py
import numpy as np
import requests
import tsgauth.oidcauth
from rich.console import Console
from rich.progress import track

console = Console()


def getOMSInfo(run: int, lowLumi: int, highLumi: int) -> dict:
    request = f"https://cmsoms.cern.ch/agg/api/v1/runs/{run}/l1algorithmtriggers?page[limit]=10000&filter[lumisection_number][GE]={lowLumi}&filter[lumisection_number][LE]={highLumi}"

    auth = tsgauth.oidcauth.DeviceAuth(
        "cmsoms-prod-public", target_client_id="cmsoms-prod", use_auth_file=True
    )

    response = requests.get(request, **auth.authparams(), verify=False)
    response_json = response.json()

    return response_json


def filterTriggers(response_json: dict, cicadaTriggers: list) -> dict:
    all_data = response_json["data"]
    cicadaLumiSections = {}

    for trigger in track(cicadaTriggers, description="Filtering for triggers"):
        cicadaLumiSections[trigger] = [
            lumiSection
            for lumiSection in all_data
            if lumiSection["attributes"]["name"] == trigger
        ]
    return cicadaLumiSections


def makeRateList(trigger: str, lumiSections: dict) -> np.ndarray:
    rates = []
    total_lumis = len(lumiSections[trigger])
    console.log(f"Total lumis for trigger: {trigger}, {total_lumis}")
    for lumiSection in lumiSections[trigger]:
        # rate = lumiSection["attributes"]["post_dt_physics_rate"]
        rate = lumiSection["attributes"]["pre_dt_before_prescale_rate"]
        rates.append(rate)
    return np.array(rates)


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
