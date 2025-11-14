#!/usr/bin/env python3
import os
import numpy as np

def buildFileList(filePath):
    allFiles = []
    for root, dirs, files in os.walk(filePath):
        for fileName in files:
            allFiles.append(
                f'{root}/{fileName}'
            )
    return allFiles

#convert to kHz
def convertEffToRate(eff, nBunches=2544):
    return eff * (float(nBunches) * 11425e-3)

#convert from kHz
def convertRateToEff(rate, nBunches=2544):
    return rate / (float(nBunches) * 11425e-3)

def getLengthScales(thresholds):
    sorted_thresholds = np.sort(np.unique(thresholds))
    threshold_deltas = sorted_thresholds[1:]-sorted_thresholds[:-1]
    lengthScaleLow = np.min(threshold_deltas)
    lengthScaleHigh = np.max(threshold_deltas)
    lengthScaleMidpoint = (lengthScaleLow+lengthScaleHigh)/2.0
    return lengthScaleLow, lengthScaleHigh, lengthScaleMidpoint
