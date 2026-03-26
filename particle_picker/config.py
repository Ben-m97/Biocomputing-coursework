from pathlib import Path


# store dir of data and output
DATA_PATH = Path("project_em_particle/all_images.npz")
OUTPUT_DIR = Path("outputs")

# manually chosen particle image IDs used as the reference set
MANUAL_SELECTED_IDS = (
    11, 12, 9, 23, 36, 33, 30, 51, 53, 58,
    77, 78, 82, 96, 121, 117, 142, 141, 143, 148,
    127, 139, 158, 154, 150, 172, 173, 174, 171, 176,
    181, 186, 187, 197, 209, 208, 218, 222, 224, 226,
    232, 240, 241, 243, 245, 270, 293, 291, 289, 299,
)

# settings for the random sample plot
RANDOM_SAMPLE_COUNT = 12
RANDOM_SAMPLE_ROWS = 3
RANDOM_SAMPLE_COLS = 4
RANDOM_SAMPLE_SEED = 1

# settings for indexed batch pages
BATCH_ROWS = 5
BATCH_COLS = 5
