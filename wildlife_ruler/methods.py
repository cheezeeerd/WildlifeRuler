from abc import ABC, abstractmethod

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from .carapace import get_back_curve, is_near_edge
from .centerline import best_mask_for_class, fill_mask_axis_1, get_centerline, longest_distance_one_mask, longest_distance_two_masks


class Method(ABC):
    @abstractmethod
    def extract_centerline(self, image: Image.Image) -> None | np.ndarray:
        pass


class MethodSAM3(Method):
    def __init__(self, model, processor, prompt: str, min_area: int = 100, threshold: float = 0.5) -> None:
        self.model = model
        self.processor = processor
        self.prompt = prompt
        self.min_area = min_area
        self.threshold = threshold

    @abstractmethod
    def _extract_centerline(self, mask: np.ndarray) -> None | np.ndarray:
        pass

    def _get_masks(self, image: Image.Image) -> list[np.ndarray]:
        inputs = self.processor(images=image, text=self.prompt, return_tensors="pt")
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(outputs, threshold=self.threshold, mask_threshold=0.5, target_sizes=[(image.height, image.width)])[0]

        masks = []
        order = results["scores"].argsort(descending=True)
        for m in results["masks"][order]:
            m = m.cpu().numpy().astype(bool)
            if m.sum() > self.min_area:
                masks.append(m)
        return masks

    def extract_mask(self, image: Image.Image) -> None | np.ndarray:
        masks = self._get_masks(image)
        if len(masks) == 0:
            return None
        elif len(masks) > 1:
            print("Image has too many masks. Taking only the one with the highest score.")
        return masks[0]

    def extract_centerline(self, image: Image.Image) -> None | np.ndarray:
        mask = self.extract_mask(image)
        if mask is None:
            return None
        return self._extract_centerline(mask)


class LongestLine(MethodSAM3):
    def _extract_centerline(self, mask: np.ndarray) -> None | np.ndarray:
        return longest_distance_one_mask(mask)


class Skeleton(MethodSAM3):
    def __init__(self, *args, fill_gap: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fill_gap = fill_gap

    def _extract_centerline(self, mask: np.ndarray) -> None | np.ndarray:
        if self.fill_gap:
            mask = fill_mask_axis_1(mask)
        return get_centerline(mask)


class TurtleCarapace(MethodSAM3):
    def __init__(self, *args, prompt: str = "shell", threshold: float = 0.3, position: float = 0.1, edge_margin: float = 0.01, **kwargs) -> None:
        super().__init__(*args, prompt=prompt, threshold=threshold, **kwargs)
        self.position = position
        self.edge_margin = edge_margin

    def _extract_centerline(self, mask: np.ndarray) -> None | np.ndarray:
        # A carapace close to the edge of the photo may be cut off.
        margin = int(self.edge_margin * max(mask.shape))
        if is_near_edge(mask, margin):
            return None
        return get_back_curve(mask, self.position)


class HeadToCloaca(Method):
    def __init__(self, model: YOLO) -> None:
        self.model = model

    def extract_centerline(self, image: Image.Image) -> None | np.ndarray:
        result = self.model.predict(image, retina_masks=True)[0]

        mask_head = best_mask_for_class(result, [0])
        mask_cloaca = best_mask_for_class(result, [2, 3])
        if mask_head is None or mask_cloaca is None:
            return None

        return longest_distance_two_masks(mask_head, mask_cloaca)
