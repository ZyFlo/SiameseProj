import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import config as cfg

# Base directory where OCT images are stored
IMAGE_DIR = "/home/fmedeiros/Downloads/2025_CODES/change_detection/data/"

# ** Define Augmentations for Training **
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomRotation(degrees=30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
    transforms.Grayscale(num_output_channels=3)
])

# ** Define Transformations for Validation & Test (No Augmentation) **
val_test_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
    transforms.Grayscale(num_output_channels=3)
])

class ChangeDetectionDataset(Dataset):
    def __init__(self, records, transform=None):
        """
        Change Detection Dataset for binary classification.

        Args:
            records (list of dict): Each dict must contain:
                - "first_oct_newname": filename of the first OCT image
                - "last_oct_newname" : filename of the last OCT image
                - "last_prog_vf_oct" : binary label (0 or 1)
            transform (torchvision.transforms, optional): transforms to apply to both images.
        """
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        sample = self.records[idx]

        # Build full paths for both OCT images
        first_path = sample['path_1']#os.path.join(IMAGE_DIR, sample["first_jpg_newname"]) #os.path.join(IMAGE_DIR, sample["first_jpg_newname"])
        last_path  = sample['path_2']#os.path.join(IMAGE_DIR, sample["last_jpg_newname"])

        # Open and convert to RGB
        img1 = Image.open(first_path).convert("RGB")
        img2 = Image.open(last_path).convert("RGB")

        # Apply transforms (or default val_test_transform if none provided)
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        else:
            img1 = val_test_transform(img1)
            img2 = val_test_transform(img2)

        # Binary label
        label = sample['label']#torch.tensor(sample["last_prog_vf_oct"], dtype=torch.float32)

        return (img1, img2), label


def get_data(
    #data_source: str = cfg.PATH_DF,
    data_source: str = cfg.PATH_DF_FGNET,#cfg.PATH_DF_CND,
    fold_idx: int = 0,
    n_splits: int = 5,
    seed: int = 42
):
    """
    Splits data by patient (first_maskedid) into train/val/test with a 60/20/20 ratio
    via n_splits-fold cross-validation. Each of the n_splits chunks will serve as 'test'
    exactly once. Within each fold:
      - test patients = chunk[fold_idx]
      - val  patients = chunk[(fold_idx + 1) % n_splits]
      - train patients = all remaining chunks

    Args:
        data_source: Path to CSV file containing columns "first_maskedid",
                     "first_oct_newname", "last_oct_newname", "last_prog_vf_oct", and (optionally) "set1".
        fold_idx:    Which fold to use as test (0 <= fold_idx < n_splits). Default=0.
        n_splits:    Number of cross-validation splits. Default=5.
        seed:        Random seed for shuffling patients. Default=42.

    Returns:
        data_train, data_val, data_test as ChangeDetectionDataset instances.
    """
    # 1) Load the CSV into a DataFrame
    df = pd.read_csv(data_source)

    # 2) Extract unique patient IDs from "first_maskedid"
    unique_patients = df["person_id"].unique() #df["img_1"].unique()#df["first_jpg_newname"].unique() #df["first_maskedid"].unique()

    # 3) Shuffle the patient IDs with the given seed
    rng = np.random.RandomState(seed)
    shuffled = unique_patients.copy()
    rng.shuffle(shuffled)

    # 4) Split the shuffled patient list into n_splits roughly equal chunks
    #    Each chunk is an array of patient IDs
    chunks = np.array_split(shuffled, n_splits)

    # 5) Build three sets of patient IDs for this fold
    test_patients = set(chunks[fold_idx])
    val_patients  = set(chunks[(fold_idx + 1) % n_splits])
    # All other chunks are for training
    train_patients = set()
    for i in range(n_splits):
        if i not in {fold_idx, (fold_idx + 1) % n_splits}:
            train_patients.update(chunks[i])

    # 6) Assign each row in the DataFrame a partition label in a new column "set1"
    #    based purely on that row's "first_maskedid"
    def assign_partition(pid):
        if pid in train_patients:
            return "train"
        elif pid in val_patients:
            return "val"
        else:
            return "test"

    df["set"] = df["person_id"].apply(assign_partition) #df["img_1"].apply(assign_partition) #df["first_jpg_newname"].apply(assign_partition) # df["first_maskedid"].apply(assign_partition)

    # 7) Convert DataFrame rows to a list of dictionaries for easy indexing
    records = df.to_dict(orient="records")

    # 8) Filter records by their new "set1" value
    train_records = [r for r in records if r["set"] == "train"]
    val_records   = [r for r in records if r["set"] == "val"]
    test_records  = [r for r in records if r["set"] == "test"]

    # 9) Instantiate Dataset objects
    data_train = ChangeDetectionDataset(train_records, transform=train_transform)
    data_val   = ChangeDetectionDataset(val_records,   transform=val_test_transform)
    data_test  = ChangeDetectionDataset(test_records,  transform=val_test_transform)

    return data_train, data_val, data_test
