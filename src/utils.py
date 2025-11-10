#!/usr/bin/env python3
import os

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
