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


### Visualise indexed batches

# create pages of images so manual particle IDs can be noted down
batch_rows = 5 # no. of rows
batch_cols = 5 # no. of columns
images_per_page = batch_rows * batch_cols # 25
total_pages = len(images) // images_per_page # 12

# loop through image pages in dataset order
for page_number in range(total_pages):
    # work out index range for the current page
    start_index = page_number * images_per_page

    # create 5 by 5 plot grid
    fig, axes = plt.subplots(batch_rows, batch_cols, figsize=(12, 12), sharex=True, sharey=True)

    # fill the page with images and label each one by its dataset index
    for offset, ax in enumerate(axes.ravel()):
        # work out which image goes in current box
        # if page starts at image 50 and offset is 3 then image_index = 53
        image_index = start_index + offset
        # display image in current box
        ax.imshow(images[image_index], cmap="gray")
        # title above image
        ax.set_title(f"img {image_index}", fontsize=9)
        ax.axis("off")

    # title for page
    fig.suptitle(f"Images {start_index} to {start_index + images_per_page - 1}")
    # tight_layout to squeeze into neat arrangement
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    # build filename for saving page
    file_output = f"{output}/indexed_batch_{page_number + 1:02d}.png"
    # save as image
    fig.savefig(file_output, dpi=150)
    # close fig after saving
    plt.close(fig)
    # lets you know file was saved
    print(f"Saved indexed batch: {file_output}")

# print image stats
print(f"Total indexed images: {len(images)}")
print(f"Images per page: {images_per_page}")
print(f"Saved indexed batch files: {total_pages}")


### Create reference and test group

# use manually chosen particle image IDs as the reference set
manual_selected_idx = np.array([
    11, 12, 9, 23, 36, 33, 30, 51, 53, 58,
    77, 78, 82, 96, 121, 117, 142, 141, 143, 148,
    127, 139, 158, 154, 150, 172, 173, 174, 171, 176,
    181, 186, 187, 197, 209, 208, 218, 222, 224, 226,
    232, 240, 241, 243, 245, 270, 293, 291, 289, 299
], dtype=int)
# use every remaining image as the candidate set
picked_selected_idx = all_indices[~np.isin(all_indices, manual_selected_idx)]

# print no. image IDs in manual and picked groups
print(f"Manual-selected count: {len(manual_selected_idx)}")
print(f"Picked-selected count: {len(picked_selected_idx)}")

# np.savez() saves data to a numpy .npz file
# output as groups.npz
# save manual_selected_idx and picked_selected_idx into the file
np.savez(f"{output}/groups.npz", manual_selected_idx = manual_selected_idx, picked_selected_idx = picked_selected_idx)
print(f"Saved group indices: {output}/groups.npz")


### Build mean reference image

# collect the manually selected reference images
manual_selected_images = image_stack[manual_selected_idx, :, :]
# average them to create the mean reference image
mean_image = manual_selected_images.mean(axis=0)

# save preview of the mean reference image
fig, ax = plt.subplots(figsize=(4, 4))
ax.imshow(mean_image, cmap="gray")
ax.set_title("Manual mean particle image")
ax.axis("off")
fig.tight_layout()
file_output = f"{output}/manual_mean_image.png"
fig.savefig(file_output, dpi=150)
plt.close(fig)

# print summary for the manual reference set and mean image
print(f"Manual-selected count: {len(manual_selected_idx)}")
print(f"Picked-selected count: {len(picked_selected_idx)}")
print(f"Saved mean reference image: {file_output}")


### Classify candidate images

# compare each candidate image to the manual mean image using correlation
decision_rows = [] # empty list used to store results for each image
for image_index in picked_selected_idx: # loop through every image ID in picked_selected_idx
    candidate_image = image_stack[image_index, :, :] # grab one image from image_stack (image_index chooses which image) and :, : means take all rows and columns
    correlation = np.corrcoef(candidate_image.ravel(), mean_image.ravel())[0, 1]
    is_particle = correlation > 0
    decision_rows.append((int(image_index), float(correlation), bool(is_particle)))

# save particle decisions for all candidate images
file_output = f"{output}/particle_decisions.csv"
with open(file_output, "w", newline="") as handle:
    handle.write("image_index,correlation,is_particle\n")
    for image_index, correlation, is_particle in decision_rows:
        # write one row into CSV file
        handle.write(f"{image_index},{correlation},{is_particle}\n")

# summarise classification counts
# count how many rows have is_particle == True
# _, _, ignores first 2 values
particle_count = sum(1 for _, _, is_particle in decision_rows if is_particle)
non_particle_count = len(decision_rows) - particle_count
print(f"Total candidate images: {len(decision_rows)}")
print(f"Classified as particles: {particle_count}")
print(f"Classified as non-particles: {non_particle_count}")
print(f"Saved particle decisions: {file_output}")
