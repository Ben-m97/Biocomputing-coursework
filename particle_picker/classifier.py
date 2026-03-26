from pathlib import Path

import numpy as np


DecisionRow = tuple[int, float, bool]


def classify_candidates(
    image_stack: np.ndarray, picked_selected_idx: np.ndarray, mean_image: np.ndarray
) -> list[DecisionRow]:
    # empty list used to store results for each image
    decision_rows = []
    # loop through every image ID in picked_selected_idx
    for image_index in picked_selected_idx:
        # grab one image from image_stack
        # image_index chooses which image and :, : means take all rows and columns
        candidate_image = image_stack[image_index, :, :]
        # flatten both images into 1D arrays before calculating correlation
        correlation = np.corrcoef(candidate_image.ravel(), mean_image.ravel())[0, 1]
        # notebook decision rule: positive correlation means particle
        is_particle = correlation > 0
        decision_rows.append((int(image_index), float(correlation), bool(is_particle)))
    return decision_rows


def save_particle_decisions(output_dir: Path, decision_rows: list[DecisionRow]) -> Path:
    # save particle decisions for all candidate images
    output_path = output_dir / "particle_decisions.csv"
    with output_path.open("w", newline="") as handle:
        handle.write("image_index,correlation,is_particle\n")
        for image_index, correlation, is_particle in decision_rows:
            # write one row into CSV file
            handle.write(f"{image_index},{correlation},{is_particle}\n")
    return output_path


def summarise_decisions(decision_rows: list[DecisionRow]) -> tuple[int, int]:
    # count how many rows have is_particle == True
    # _, _, ignores the first 2 values in each row
    particle_count = sum(1 for _, _, is_particle in decision_rows if is_particle)
    non_particle_count = len(decision_rows) - particle_count
    return particle_count, non_particle_count
