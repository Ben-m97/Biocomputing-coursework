from pathlib import Path

import numpy as np


def load_image_stack(data_path: Path) -> np.ndarray:
    # load npz data using np.load
    # stores data as arrays
    archive = np.load(data_path)
    # archive contains 1 array "arr_0"
    return archive["arr_0"]


def split_images(image_stack: np.ndarray) -> list[np.ndarray]:
    # split image_stack into a list of individual 2D images
    return [image_stack[i, :, :] for i in range(image_stack.shape[0])]


def dataset_info(image_stack: np.ndarray) -> dict[str, object]:
    # collect basic info about the dataset for printing in preprocess.py
    return {
        "num_images": int(image_stack.shape[0]),
        "image_shape": tuple(image_stack.shape[1:]),
        "pixel_min": float(image_stack.min()),
        "pixel_max": float(image_stack.max()),
    }
