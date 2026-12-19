
import os
import shutil
import random

SOURCE_DIR = "dataset"
OUTPUT_DIR = "dataset_split"

random.seed(42)

classes = [
    folder for folder in os.listdir(SOURCE_DIR)
    if os.path.isdir(os.path.join(SOURCE_DIR, folder))
]

indices = sorted({
    file.split("_")[-1].split(".")[0]
    for file in os.listdir(os.path.join(SOURCE_DIR, "clean"))
})

random.shuffle(indices)

total = len(indices)
train_end = int(total * 0.70)
val_end = train_end + int(total * 0.15)

assignment = {}

for index, image_index in enumerate(indices):
    if index < train_end:
        assignment[image_index] = "train"
    elif index < val_end:
        assignment[image_index] = "val"
    else:
        assignment[image_index] = "test"

for split in ["train", "val", "test"]:
    for class_name in classes:
        os.makedirs(
            os.path.join(OUTPUT_DIR, split, class_name),
            exist_ok=True
        )

for class_name in classes:
    class_path = os.path.join(SOURCE_DIR, class_name)

    for file_name in os.listdir(class_path):
        image_index = file_name.split("_")[-1].split(".")[0]
        split = assignment[image_index]

        source = os.path.join(class_path, file_name)
        destination = os.path.join(
            OUTPUT_DIR,
            split,
            class_name,
            file_name
        )

        shutil.copy(source, destination)

print("Dataset split completed.")

for split in ["train", "val", "test"]:
    print(f"\n{split.upper()} images:")

    for class_name in classes:
        folder = os.path.join(OUTPUT_DIR, split, class_name)
        print(f"{class_name}: {len(os.listdir(folder))}")
