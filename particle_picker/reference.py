from pathlib import Path

import numpy as np


def create_reference_groups(
    num_images: int, manual_selected_ids: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    # make numbered list for every image
    # num_images means "how many images?"
    all_indices = np.arange(num_images)
    # store manually chosen particle image IDs as numpy array
    manual_selected_idx = np.array(manual_selected_ids, dtype=int)
    # use every remaining image as the candidate set
    picked_selected_idx = all_indices[~np.isin(all_indices, manual_selected_idx)]
    return manual_selected_idx, picked_selected_idx


def save_groups(
    output_dir: Path, manual_selected_idx: np.ndarray, picked_selected_idx: np.ndarray
) -> Path:
    # np.savez() saves data to a numpy .npz file
    # save manual_selected_idx and picked_selected_idx into the file
    output_path = output_dir / "groups.npz"
    np.savez(
        output_path,
        manual_selected_idx=manual_selected_idx,
        picked_selected_idx=picked_selected_idx,
    )
    return output_path


def build_mean_image(image_stack: np.ndarray, manual_selected_idx: np.ndarray) -> np.ndarray:
    # collect the manually selected reference images
    manual_selected_images = image_stack[manual_selected_idx, :, :]
    # average them to create the mean reference image
    return manual_selected_images.mean(axis=0)
