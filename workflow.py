import matplotlib.pyplot as plt
import numpy as np

# store dir of data and output
data = "project_em_particle/all_images.npz"
output = "outputs"

# load npz data using np.load
# stores data as arrays
archive = np.load(data)
# archive contains 1 array "arr_0"
print(archive)
# extract arrays inside arr_0
image_stack = archive["arr_0"]
# contains 3D array "[[[]]]" of numbers
print(image_stack)
# split image_stack into a list of individual 2D images, a 2D array "[[]]" i.e. list of lists
images = [image_stack[i, :, :] for i in range(image_stack.shape[0])]

# print basic info
print(f"Number of images: {len(images)}")
print(f"Image shape: {images[0].shape}")
print(f"Pixel value min: {image_stack.min():.4f}")
print(f"Pixel value max: {image_stack.max():.4f}")