import numpy as np

from .centerline import longest_distance_one_mask


def is_near_edge(mask: np.ndarray, margin: int) -> bool:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return False
    height, width = mask.shape
    return bool(rows.min() < margin or cols.min() < margin or rows.max() >= height - margin or cols.max() >= width - margin)


def get_axes(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    direction = (end - start) / np.linalg.norm(end - start)
    up = np.array([direction[1], -direction[0]])
    if up[1] > 0:
        up = -up
    return direction, up


def get_height_range(along: np.ndarray, heights: np.ndarray, position: float) -> tuple[float, float] | None:
    selected = heights[np.abs(along - position) < 1.5]
    if selected.size == 0:
        return None
    return selected.min(), selected.max()


# The tail is at the narrower end of the carapace.
def find_tail(points: np.ndarray, end1: np.ndarray, end2: np.ndarray) -> np.ndarray | None:
    direction, up = get_axes(end1, end2)
    along = (points - end1) @ direction
    heights = (points - end1) @ up
    length = np.linalg.norm(end2 - end1)
    range1 = get_height_range(along, heights, 0.1 * length)
    range2 = get_height_range(along, heights, 0.9 * length)
    if range1 is None or range2 is None:
        return None
    low1, high1 = range1
    low2, high2 = range2
    if high1 - low1 < high2 - low2:
        return end1
    return end2


# Position is 0 at the top of the carapace and 0.5 in its middle. The top is the upper side in the photo.
def get_back_curve(carapace: np.ndarray, position: float = 0.1, front_margin: float = 0.05, n_points: int = 400) -> None | np.ndarray:
    ends = longest_distance_one_mask(carapace)
    if ends is None:
        return None

    # All points are (x, y).
    points = np.argwhere(carapace)[:, ::-1].astype(np.float64)
    end1, end2 = ends[:, ::-1].astype(np.float64)
    tail = find_tail(points, end1, end2)
    if tail is None:
        return None
    direction, up = get_axes(tail, points.mean(axis=0))
    along = (points - tail) @ direction
    heights = (points - tail) @ up

    front_range = get_height_range(along, heights, (1 - front_margin) * along.max())
    if front_range is None:
        return None
    low, high = front_range
    front_height = high - position * (high - low)
    front_positions = along[np.abs(heights - front_height) < 1.5]
    if front_positions.size == 0:
        return None
    front_along = front_positions.max()
    front = tail + front_along * direction + front_height * up

    middle_range = get_height_range(along, heights, front_along / 2)
    if middle_range is None:
        return None
    low, high = middle_range
    middle_height = high - position * (high - low)
    middle = tail + front_along / 2 * direction + middle_height * up

    # Quadratic Bezier curve passing through the front, middle and tail.
    control = 2 * middle - (front + tail) / 2
    t = np.linspace(0, 1, n_points)[:, np.newaxis]
    curve = (1 - t) ** 2 * front + 2 * t * (1 - t) * control + t**2 * tail
    return curve[:, ::-1]
