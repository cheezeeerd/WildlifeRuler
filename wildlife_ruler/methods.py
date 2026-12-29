from abc import ABC, abstractmethod
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from .centerline import best_mask_for_class, get_centerline, fill_mask_axis_1, longest_distance_one_mask, longest_distance_two_masks


# TODO: move it
def resize_mask(mask: np.ndarray, new_shape: tuple[int, int]) -> np.ndarray:
    return cv2.resize(
        mask.astype(np.uint8),
        (new_shape[1], new_shape[0]),
        interpolation=cv2.INTER_NEAREST
    ).astype(bool)


class Method(ABC):
    @abstractmethod
    def extract_centerline(self, image: Image.Image) -> None | np.ndarray:
        pass


class MethodSAM3(Method):
    def __init__(self, model, processor, prompt: str, min_area: int = 100) -> None:
        self.model = model
        self.processor = processor
        self.prompt = prompt
        self.min_area = min_area

    @abstractmethod
    def _extract_centerline(self, mask: np.ndarray) -> None | np.ndarray:
        pass

    def _get_masks(self, image: Image.Image) -> list[np.ndarray]:
        inference_state = self.processor.set_image(image)
        self.processor.reset_all_prompts(inference_state)
        inference_state = self.processor.set_text_prompt(state=inference_state, prompt=self.prompt)

        masks = []
        for m in inference_state["masks"]:
            m = m.cpu().numpy().astype(bool)
            if m.ndim == 3 and m.shape[0] == 1:
                m = m[0]
            if m.sum() > self.min_area:
                masks.append(m)
        return masks

    def extract_centerline(self, image: Image.Image) -> None | np.ndarray:
        masks = self._get_masks(image)
        if len(masks) == 0:
            return None
        elif len(masks) > 1:
            print("Image has too many masks. Taking only the first one.")
        return self._extract_centerline(masks[0])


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


class HeadToCloaca(Method):
    def __init__(self, model: YOLO) -> None:
        self.model = model

    def extract_centerline(self, image: Image.Image) -> None | np.ndarray:
        result = self.model.predict(image)[0]

        mask_head = best_mask_for_class(result, [0])
        mask_cloaca = best_mask_for_class(result, [2, 3])
        if mask_head is None or mask_cloaca is None:
            return None

        mask_head = resize_mask(mask_head, result.orig_shape)
        mask_cloaca = resize_mask(mask_cloaca, result.orig_shape)

        return longest_distance_two_masks(mask_head, mask_cloaca)
