import cv2
import networkx as nx
import numpy as np
import torch
from scipy.ndimage import binary_erosion, label
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from skimage.morphology import skeletonize
from ultralytics.engine.results import Results


def best_mask_for_class(result: Results, class_ids: list[int]) -> None | np.ndarray:
    if result.masks is None or result.boxes is None:
        return None

    conf = result.boxes.conf
    cls = torch.as_tensor(result.boxes.cls)

    class_ids_tensor = torch.as_tensor(class_ids, device=cls.device)
    valid = torch.isin(cls, class_ids_tensor)
    idx = valid.nonzero(as_tuple=True)[0]
    if len(idx) == 0:
        return None

    best = idx[conf[idx].argmax()]
    mask = result.masks.data[best]
    return to_binary_mask(mask)


def boundary(mask: np.ndarray) -> np.ndarray:
    eroded = binary_erosion(mask)
    return mask & ~eroded


def filter_small_components(labeled, min_area):
    labels = np.unique(labeled)
    labels = labels[labels != 0]

    areas = {l: np.sum(labeled == l) for l in labels}
    keep = [l for l in labels if areas[l] >= min_area]

    out = np.zeros_like(labeled)
    for new_label, old_label in enumerate(keep, start=1):
        out[labeled == old_label] = new_label

    return out, len(keep)


# TODO: axis_1 is not nice
def fill_mask_axis_1(mask, tol_ratio=0.25, min_area=100):
    labeled, n = label(mask)
    labeled, n = filter_small_components(labeled, min_area)

    if n != 2:
        return mask

    mask1 = labeled == 1
    mask2 = labeled == 2
    idx1 = np.where(mask1)
    idx2 = np.where(mask2)
    if np.mean(idx1[1]) > np.mean(idx2[1]):
        mask1, mask2 = mask2, mask1

    col_min = []
    col_max = []
    for i in range(mask.shape[0]):
        cols1 = np.where(mask1[i])[0]
        cols2 = np.where(mask2[i])[0]
        col_min.append(cols1[-1] if len(cols1) > 0 else -np.inf)
        col_max.append(cols2[0] if len(cols2) > 0 else np.inf)

    border_diff = np.min(np.array(col_max) - np.array(col_min))

    if border_diff < 0 or not np.isfinite(border_diff):
        return mask

    filled = mask.copy()
    for i, (c_min, c_max) in enumerate(zip(col_min, col_max)):
        if c_max - c_min <= (1 + tol_ratio) * border_diff:
            filled[i, c_min : c_max + 1] = True
    return filled


def get_centerline(mask: None | np.ndarray) -> None | np.ndarray:
    if mask is None:
        return None

    # Limit thinning to the occupied rectangle, then translate the path back to the photo.
    mask = mask > 0
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    skeleton = skeletonize(mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])

    # The graph is undirected. Only add edges to pixels later in row-major order.
    G = nx.Graph()
    ys, xs = np.where(skeleton)
    for y, x in zip(ys.tolist(), xs.tolist()):
        for dy, dx in [(0, 1), (1, -1), (1, 0), (1, 1)]:
            ny, nx_ = y + dy, x + dx
            if ny < skeleton.shape[0] and 0 <= nx_ < skeleton.shape[1] and skeleton[ny, nx_]:
                G.add_edge((y, x), (ny, nx_))

    # Find endpoints (degree == 1)
    endpoints = [n for n in G.nodes if G.degree[n] == 1]

    # One search per endpoint gives distances to every reachable endpoint.
    best_pair = None
    max_distance = 0
    for i, source in enumerate(endpoints[:-1]):
        distances = nx.single_source_shortest_path_length(G, source)
        for target in endpoints[i + 1 :]:
            distance = distances.get(target, 0)
            if distance > max_distance:
                max_distance = distance
                best_pair = source, target

    if best_pair is None:
        return None

    # Use the same bidirectional search to resolve ties between equally short paths.
    return np.array(nx.shortest_path(G, *best_pair)) + [rows[0], cols[0]]


def _mask_hull(mask: np.ndarray, *, row_order: bool = False) -> np.ndarray:
    # Only the external contours can contribute vertices to the convex hull.
    binary = np.ascontiguousarray(mask, dtype=bool).view(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=int)
    # OpenCV gives (x, y). Put the pixels back in (row, column) order as in argwhere.
    points = np.unique(np.concatenate(contours)[:, 0, ::-1], axis=0).astype(int)
    if len(points) <= 2:
        return points

    # A straight line has two extremes but no 2D hull.
    y, x = (points - points[0]).T
    if np.all(y * x[-1] == x * y[-1]):
        return points[[0, -1]]

    vertices = ConvexHull(points).vertices
    if row_order:
        # Preserve argwhere's tie breaking when comparing two masks.
        vertices = np.sort(vertices)
    return points[vertices]


def longest_distance_one_mask(mask: None | np.ndarray) -> None | np.ndarray:
    if mask is None:
        return None

    hull = _mask_hull(mask)
    if len(hull) < 2:
        return None

    i, j = max_coords(cdist(hull, hull))

    return np.array((hull[i], hull[j]))


def longest_distance_two_masks(mask1: None | np.ndarray, mask2: None | np.ndarray) -> None | np.ndarray:
    if mask1 is None or mask2 is None:
        return None

    b1 = _mask_hull(mask1, row_order=True)
    b2 = _mask_hull(mask2, row_order=True)

    if len(b1) == 0 or len(b2) == 0:
        return None

    i, j = max_coords(cdist(b1, b2))

    return np.array((b1[i], b2[j]))


def max_coords(A: np.ndarray):
    return np.unravel_index(np.argmax(A), A.shape)


def to_binary_mask(mask) -> np.ndarray:
    mask_bool = mask.data.cpu().detach().bool()
    if mask_bool.ndim == 2:
        return mask_bool.numpy()
    elif mask_bool.ndim == 3:
        assert mask_bool.shape[0] == 1
        return mask_bool[0].numpy()
    raise ValueError("Wrong input shape")
