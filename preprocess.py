from particle_picker.config import (
    BATCH_COLS,
    BATCH_ROWS,
    DATA_PATH,
    MANUAL_SELECTED_IDS,
    OUTPUT_DIR,
    RANDOM_SAMPLE_COLS,
    RANDOM_SAMPLE_COUNT,
    RANDOM_SAMPLE_ROWS,
    RANDOM_SAMPLE_SEED,
)
from particle_picker.data import dataset_info, load_image_stack, split_images
from particle_picker.reference import build_mean_image, create_reference_groups
from particle_picker.visualisation import (
    save_indexed_batches,
    save_mean_image,
    save_random_sample_plot,
)


def main() -> None:
    # create outputs folder if it does not already exist
    OUTPUT_DIR.mkdir(exist_ok=True)

    # load data and split into individual images
    image_stack = load_image_stack(DATA_PATH)
    images = split_images(image_stack)
    # collect basic info for printing
    info = dataset_info(image_stack)

    # print basic dataset info
    print(f"Number of images: {info['num_images']}")
    print(f"Image shape: {info['image_shape']}")
    print(f"Pixel value min: {info['pixel_min']:.4f}")
    print(f"Pixel value max: {info['pixel_max']:.4f}")

    # build the same manual mean image used by the classifier
    manual_selected_idx, _ = create_reference_groups(
        image_stack.shape[0], MANUAL_SELECTED_IDS
    )
    mean_image = build_mean_image(image_stack, manual_selected_idx)

    # save exploratory plots
    sample_plot_path = save_random_sample_plot(
        OUTPUT_DIR,
        images,
        RANDOM_SAMPLE_COUNT,
        RANDOM_SAMPLE_ROWS,
        RANDOM_SAMPLE_COLS,
        RANDOM_SAMPLE_SEED,
    )
    total_pages = save_indexed_batches(OUTPUT_DIR, images, BATCH_ROWS, BATCH_COLS)
    mean_image_path = save_mean_image(OUTPUT_DIR, mean_image)

    # print image stats for indexed pages
    print(f"Saved sample plot: {sample_plot_path}")
    print(f"Total indexed images: {len(images)}")
    print(f"Images per page: {BATCH_ROWS * BATCH_COLS}")
    print(f"Saved indexed batch files: {total_pages}")
    print(f"Saved mean reference image: {mean_image_path}")


if __name__ == "__main__":
    main()
