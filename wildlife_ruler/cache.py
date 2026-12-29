import pickle
from abc import ABC, abstractmethod

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from wildlife_tools.data.cache import CacheMixin


def encode_mask(mask: None | np.ndarray) -> None | dict | list[dict]:
    if mask is None:
        return None
    if mask.ndim == 3:
        return [encode_mask(m) for m in mask]
    return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))


def decode_mask(rle: None | dict | list[dict]) -> None | np.ndarray:
    if rle is None:
        return None
    if isinstance(rle, list):
        return np.stack([decode_mask(x) for x in rle])
    return mask_utils.decode(rle).astype(bool)


class MaskCacheMixin(CacheMixin, ABC):
    @abstractmethod
    def compute_mask(self, image: Image.Image) -> None | np.ndarray:
        pass

    def extract_mask(self, image: Image.Image, image_id: None | str = None) -> None | np.ndarray:
        if self.cache_path is None or image_id is None:
            return self.compute_mask(image)

        key = str(image_id).encode()
        with self._open_env() as env, env.begin() as txn:
            value = txn.get(key)
        if value is not None:
            return decode_mask(pickle.loads(value))

        mask = self.compute_mask(image)
        value = pickle.dumps(encode_mask(mask), protocol=pickle.HIGHEST_PROTOCOL)
        with self._open_env() as env, env.begin(write=True) as txn:
            txn.put(key, value)
        return mask
