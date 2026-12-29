import numpy as np
from scipy.ndimage import gaussian_filter1d

from .ruler import Ruler


def smooth_centerline(centerline: np.ndarray, sigma: float) -> np.ndarray:
    points = centerline.astype(np.float64)
    if len(points) <= 2 or sigma <= 0:
        return points
    pad = min(int(4 * sigma), len(points) - 1)
    if pad == 0:
        return points
    padded = np.pad(points, ((pad, pad), (0, 0)), mode="reflect", reflect_type="odd")
    smoothed = gaussian_filter1d(padded, min(sigma, pad / 4), axis=0)
    return smoothed[pad:-pad]


def cm_per_pixel(points: np.ndarray, ruler: Ruler) -> np.ndarray:
    if ruler.ratio == 1:
        return np.full(len(points), 1 / ruler.spacing)
    positions = (points - ruler.origin) @ ruler.direction
    denominator = ruler.spacing + positions * (ruler.ratio - 1)
    denominator = np.where(denominator > 0, denominator, np.nan)
    return (ruler.ratio - 1) / np.log(ruler.ratio) / denominator


def measure_length(centerline: None | np.ndarray, ruler: Ruler, sigma: float = 10, n_steps: int = 1000) -> float:
    if centerline is None or len(centerline) < 2 or np.isnan(ruler.pixels_per_cm):
        return np.nan

    if not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer.")

    # Centerlines are (row, col), rulers are (x, y).
    points = smooth_centerline(centerline, sigma)[:, ::-1]
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0], np.cumsum(distances)])
    step = cumulative[-1] / n_steps
    middles = (np.arange(n_steps) + 0.5) * step
    x = np.interp(middles, cumulative, points[:, 0])
    y = np.interp(middles, cumulative, points[:, 1])
    return float(np.sum(step * cm_per_pixel(np.column_stack([x, y]), ruler)))
