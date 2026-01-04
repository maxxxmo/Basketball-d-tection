import os
import shutil
import random
from pathlib import Path
import yaml

# =======================
# CONFIG
# =======================
SRC_DATASET_DIR = Path("active_dataset")
OUT_DATASET_DIR = Path("active_dataset_splitted")
TRAIN_RATIO = 0.8  # 80% train, 20% val
NEW_DATA_YAML = OUT_DATASET_DIR / "data.yaml"

# =======================
# LISTE DES FICHIERS
# =======================
images = list((SRC_DATASET_DIR / "images").glob("*.jpg"))
labels = list((SRC_DATASET_DIR / "labels").glob("*.txt"))

images.sort()
labels.sort()

assert len(images) == len(labels), "Nombre d'images et de labels différent !"

# =======================
# MELANGE
# =======================
combined = list(zip(images, labels))
random.shuffle(combined)
images, labels = zip(*combined)

# =======================
# SPLIT TRAIN / VAL
# =======================
split_idx = int(len(images) * TRAIN_RATIO)
train_imgs, val_imgs = images[:split_idx], images[split_idx:]
train_lbls, val_lbls = labels[:split_idx], labels[split_idx:]

# =======================
# CREATION DES DOSSIERS
# =======================
for folder in ["train/images", "train/labels", "val/images", "val/labels"]:
    os.makedirs(OUT_DATASET_DIR / folder, exist_ok=True)

# =======================
# COPIE DES FICHIERS
# =======================
for src, dst_folder in zip([train_imgs, train_lbls], ["train/images", "train/labels"]):
    for f in src:
        shutil.copy(f, OUT_DATASET_DIR / dst_folder / f.name)

for src, dst_folder in zip([val_imgs, val_lbls], ["val/images", "val/labels"]):
    for f in src:
        shutil.copy(f, OUT_DATASET_DIR / dst_folder / f.name)

# =======================
# RECREATION DU data.yaml
# =======================
classes_txt = SRC_DATASET_DIR / "classes.txt"
with open(classes_txt) as f:
    names = [x.strip() for x in f.readlines()]

data_yaml = {
    'train': str(OUT_DATASET_DIR / "train/images"),
    'val': str(OUT_DATASET_DIR / "val/images"),
    'nc': len(names),
    'names': names
}

with open(NEW_DATA_YAML, 'w') as f:
    yaml.dump(data_yaml, f)

print("Split terminé. Nouveau data.yaml :", NEW_DATA_YAML)
