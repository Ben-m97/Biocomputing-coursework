from particle_picker.classifier import (
    classify_candidates,
    save_particle_decisions,
    summarise_decisions,
)
from particle_picker.config import DATA_PATH, MANUAL_SELECTED_IDS, OUTPUT_DIR
from particle_picker.data import load_image_stack
from particle_picker.reference import (
    build_mean_image,
    create_reference_groups,
    save_groups,
)


def main() -> None:
    # create outputs folder if it does not already exist
    OUTPUT_DIR.mkdir(exist_ok=True)

    # load image stack from data file
    image_stack = load_image_stack(DATA_PATH)
    # create manual reference and candidate groups
    manual_selected_idx, picked_selected_idx = create_reference_groups(
        image_stack.shape[0], MANUAL_SELECTED_IDS
    )
    # save group indices as .npz file
    groups_path = save_groups(OUTPUT_DIR, manual_selected_idx, picked_selected_idx)

    # build the mean reference image from manual particle images
    mean_image = build_mean_image(image_stack, manual_selected_idx)

    # classify every candidate image against the mean image
    decision_rows = classify_candidates(image_stack, picked_selected_idx, mean_image)
    # save classification results to CSV file
    decisions_path = save_particle_decisions(OUTPUT_DIR, decision_rows)
    # count particle and non-particle decisions
    particle_count, non_particle_count = summarise_decisions(decision_rows)

    # print summary for the core pipeline outputs
    print(f"Manual-selected count: {len(manual_selected_idx)}")
    print(f"Picked-selected count: {len(picked_selected_idx)}")
    print(f"Saved group indices: {groups_path}")
    print(f"Total candidate images: {len(decision_rows)}")
    print(f"Classified as particles: {particle_count}")
    print(f"Classified as non-particles: {non_particle_count}")
    print(f"Saved particle decisions: {decisions_path}")


if __name__ == "__main__":
    main()
