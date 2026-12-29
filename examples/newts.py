"""
Created on Mon Feb 23 14:43:14 2026

@author: karl
"""

import os

import pandas as pd
from ultralytics import YOLO
from wildlife_datasets.datasets import NewtsKent

from wildlife_ruler import ruler as RulerInference
from wildlife_ruler.legacy import keypoints as FindMeasureKeypoints
from wildlife_ruler.legacy import measure as measureLength

root = "/data/wildlife_datasets/newts_kent"
n_test = 10

model_path = os.path.join("weights", "newt-detector.pt")

model = YOLO(model_path)
dataset = NewtsKent(root)

dataset.set_absolute_paths()

metadata = dataset.metadata[:n_test].reset_index(drop=True)

rows = []
for i in range(len(metadata)):
    image = dataset.get_image(i)
    origin, pixel_to_cm, ratio, points, direction = RulerInference.infer_and_draw(image, 768)
    result = model.predict(image)[0]
    row = {
        "rulerOrigin": origin,
        "pixelToCm": pixel_to_cm,
        "progressionRatio": ratio,
        "rulerPoints": points,
        "rulerDirection": direction,
        "lengthMeasurePoints": FindMeasureKeypoints.get_point_sequence(result),
    }
    row["length"] = measureLength.measure_animal(row)
    rows.append(row)

metadata = metadata.join(pd.DataFrame(rows))
metadata.to_csv("results.csv", index=False)
