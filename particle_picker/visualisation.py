from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_mean_image(output_dir: Path, mean_image: np.ndarray) -> Path:
    # save preview of the mean reference image
    output_path = output_dir / "manual_mean_image.png"
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(mean_image, cmap="gray")
    ax.set_title("Manual mean particle image")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_random_sample_plot(
    output_dir: Path,
    images: list[np.ndarray],
    sample_count: int,
    sample_rows: int,
    sample_cols: int,
    sample_seed: int,
) -> Path:
    # create random number generator (rng)
    # sample_seed makes randomness repeatable
    rng = np.random.default_rng(sample_seed)
    # pick sample_count random images from list images
    # replace = False (don't pick same image twice)
    indices = rng.choice(len(images), size=sample_count, replace=False)

    # create plot with sample_rows rows and sample_cols columns
    # sharex=True, sharey=True to make x/y scaling between images the same
    fig, axes = plt.subplots(
        sample_rows,
        sample_cols,
        figsize=(8, 6),
        sharex=True,
        sharey=True,
    )
    # loop through sampled images in plot
    for ax, image_index in zip(axes.ravel(), indices):
        ax.imshow(images[image_index], cmap="gray")
        ax.set_title(f"img {image_index}")
        ax.axis("off")

    fig.suptitle("Random cryo-EM images")
    fig.tight_layout()
    output_path = output_dir / "random_samples.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_indexed_batches(
    output_dir: Path, images: list[np.ndarray], batch_rows: int, batch_cols: int
) -> int:
    # 25 images per page in a 5 by 5 grid
    images_per_page = batch_rows * batch_cols
    # 300 images / 25 per page = 12 pages
    total_pages = len(images) // images_per_page

    # loop through image pages in dataset order
    for page_number in range(total_pages):
        # work out index range for the current page
        start_index = page_number * images_per_page

        # create 5 by 5 plot grid
        fig, axes = plt.subplots(
            batch_rows,
            batch_cols,
            figsize=(12, 12),
            sharex=True,
            sharey=True,
        )
        # fill the page with images and label each one by its dataset index
        for offset, ax in enumerate(axes.ravel()):
            # if page starts at image 50 and offset is 3 then image_index = 53
            image_index = start_index + offset
            ax.imshow(images[image_index], cmap="gray")
            ax.set_title(f"img {image_index}", fontsize=9)
            ax.axis("off")

        # title for page
        fig.suptitle(f"Images {start_index} to {start_index + images_per_page - 1}")
        fig.tight_layout(rect=(0, 0, 1, 0.97))

        # build filename for saving page
        output_path = output_dir / f"indexed_batch_{page_number + 1:02d}.png"
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

    return total_pages
