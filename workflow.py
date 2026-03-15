import matplotlib.pyplot as plt
import numpy as np

# store dir of data and output
data = "project_em_particle/all_images.npz"
output = "outputs"


### Understand data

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

# plot random sample images
# 12 images
N = 12
# create random number generator (rng)
# 1 is the seed, makes randomness repeatable
rng = np.random.default_rng(1)
# pick N random images from list images
# replace = False (don't pick same image twice)
indices = rng.choice(len(images), size=N, replace=False)

# create plot with 3 rows and 4 columns
# size is 8 by 6
# sharex=True, sharey=True to make x/y scaling between images the same
fig, axes = plt.subplots(3, 4, figsize=(8, 6), sharex=True, sharey=True)
# loop through 12 images in plot
# axes.ravel() flattens 3x4 grid into list of 12 axes
# zip() pairs the first axis with the second index, the second with the second index etc
# ensures each frame in the plot gets 1 random image
for ax, i in zip(axes.ravel(), indices):
    ax.imshow(images[i], cmap="gray") # put the image at position i into the frame and show it in gray
    ax.set_title(f"img {i}") # title is index of the image in list
    ax.axis("off") # hide axis lines so it doesn't look like a graph

fig.suptitle("Random cryo-EM images") # give whole plot a title
fig.tight_layout() # prevents images from overlapping or squishing
file_output = f"{output}/random_samples.png" # create route to output folder
fig.savefig(file_output, dpi=150) # save as png, dpi controls image resolution
print(f"Saved sample plot: {file_output}") # print confirmation message


### Create reproducible groups

# make numbered list for every image
# len(images) means "how many images?"
# np.arrange() arranges from 0 and counts up
all_indices = np.arange(len(images))

# random number generator with seed 1
rng = np.random.default_rng(1)
# randomly shuffles all_indicies
rng.shuffle(all_indices)

# create reference and test group
manual_size = 50
picked_size = 50
# take first 50 random image IDs and store in manual group
manual_selected_idx = all_indices[:manual_size]
# take next 50 and store in picked group
picked_selected_idx = all_indices[manual_size : manual_size + picked_size]

# print no. image IDs in manual and picked groups
print(f"Manual-selected count: {len(manual_selected_idx)}")
print(f"Picked-selected count: {len(picked_selected_idx)}")

# np.savez() saves data to a numpy .npz file
# output as groups.npz
# save manual_selected_idx and picked_selected_idx into the file
np.savez(f"{output}/groups.npz", manual_selected_idx = manual_selected_idx, picked_selected_idx = picked_selected_idx)
print(f"Saved group indices: {output}/groups.npz")