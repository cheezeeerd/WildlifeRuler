import os

import pandas as pd
from wildlife_datasets.datasets import Dataset_Folder, DownloadURL


class BarraRulerDataset445(DownloadURL, Dataset_Folder):
    # The original images were removed from later commits.
    commit_images = "40fe80175ebcb086b579cbb57d591351e573da20"
    commit_scales = "2f173fcaf5372f1e1f8a5cb6eeff3a3e46b8f9b7"
    downloads = [
        (f"https://github.com/dmitryako/BarraRulerDataset445/archive/{commit_images}.zip", "images.zip"),
        (f"https://raw.githubusercontent.com/dmitryako/BarraRulerDataset445/{commit_scales}/map_filename_to_scales/Anderson_mapFilenamesToScales_DK170224.txt", "scales.csv"),
    ]
    extract_add_folder = False

    def modify_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        path = os.path.join(self.get_root(), "scales.csv")
        scales = pd.read_csv(path, header=None, names=["file", "name", "id", "pixels_per_mm"], index_col="file")
        files = df["path"].apply(os.path.basename)
        df["pixels_per_cm"] = 10 * files.map(scales["pixels_per_mm"])
        return df
