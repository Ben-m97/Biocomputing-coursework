# Biocomputing Coursework

Simple cryo-EM particle picking pipeline for classifying image patches as particle or non-particle.

## Requirements

- Python 3
- NumPy for the core pipeline in main.py
- NumPy and Matplotlib for the preprocessing and visualisation steps in preprocess.py

## Files

- main.py
  Runs the core pipeline:
  loads the image stack, builds the manual reference set, classifies the remaining images, and saves the decision table.

- preprocess.py
  Runs the exploratory preprocessing steps:
  prints dataset info, saves a random sample plot, exports indexed image batches for manual review, and saves the manual mean reference image preview.

- particle_picker/
  Package containing the shared pipeline code:
  configuration, data loading, reference-set logic, and classifier logic.

## Outputs

Running main.py produces:

- outputs/groups.npz
- outputs/particle_decisions.csv

Running preprocess.py produces:

- outputs/random_samples.png
- outputs/indexed_batch_01.png to outputs/indexed_batch_12.png
- outputs/manual_mean_image.png

## Usage

Run the core classifier:

- python main.py

Run the preprocessing/visualisation steps:

- python preprocess.py

## Notes

- The classifier uses the manually chosen reference particle IDs stored in particle_picker/config.py.
- Candidate images are classified using correlation against the manual mean image.
- The current rule is the notebook rule: correlation greater than 0 means particle.
