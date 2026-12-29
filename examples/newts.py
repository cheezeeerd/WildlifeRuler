"""
Created on Mon Feb 23 14:43:14 2026

@author: karl
"""

import os

import pandas as pd
from ultralytics import YOLO
from wildlife_datasets.datasets import NewtsKent

from wildlife_ruler.legacy import keypoints as FindMeasureKeypoints
from wildlife_ruler.legacy import measure as measureLength
from wildlife_ruler.ruler import RulerNet

root = "/data/wildlife_datasets/newts_kent"
n_test = 10

model_path = os.path.join("weights", "newt-detector.pt")

model = YOLO(model_path)
ruler_net = RulerNet()
dataset = NewtsKent(root)

dataset.set_absolute_paths()

metadata = dataset.metadata[:n_test].reset_index(drop=True)

rows = []
for i in range(len(metadata)):
    image = dataset.get_image(i)
    ruler = ruler_net.predict(image)
    result = model.predict(image)[0]
    row = {
        "rulerOrigin": ruler.origin,
        "pixelToCm": ruler.spacing,
        "progressionRatio": ruler.ratio,
        "rulerPoints": ruler.points,
        "rulerDirection": ruler.direction,
        "lengthMeasurePoints": FindMeasureKeypoints.get_point_sequence(result),
    }
    row["length"] = measureLength.measure_animal(row)
    rows.append(row)

metadata = metadata.join(pd.DataFrame(rows))
metadata.to_csv("results.csv", index=False)
