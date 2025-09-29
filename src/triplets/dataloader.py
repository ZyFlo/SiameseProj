import os
import pandas as pd
import random
from PIL import Image
from icecream import ic
import numpy as np
import config as cfg

import torch
from torch.utils.data import Dataset
from torchvision import transforms

# ** Define Augmentations for Training **
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(degrees=30),          # Random rotation ±30°
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Adjust brightness/contrast
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),  # Apply blur
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ** Define Transformations for Validation & Test (No Augmentation) **
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


class TripletDataset(Dataset):
    """
    Dataset that returns (anchor, positive, negative) triplets based on the `pairs.csv` file.
    - Anchor is always the “first” exam image.
    - If query_prog_vf_oct == 1: last exam → positive, second exam → negative.
      If query_prog_vf_oct == 0: second exam → positive, last exam → negative.

    Expects `pairs.csv` to have columns:
      - first_jpg_newname
      - second_jpg_newname
      - last_jpg_newname
      - query_prog_vf_oct

    And that the images have already been copied/renamed into `images_dir` with exactly those filenames.
    """
    def __init__(self, csv_file: str = '/home/fmedeiros/Downloads/2025_CODES/change_detection/data/pairs.csv', images_dir: str = "/home/fmedeiros/Downloads/2025_CODES/change_detection/data/images", train: bool = True):
        """
        Args:
            csv_file (str): Path to 'pairs.csv'.
            images_dir (str): Directory where 'first_<eye_id>.jpg', 'second_<eye_id>.jpg',
                              and 'last_<eye_id>.jpg' reside.
            train (bool): If True, use `train_transform` on anchor/positive; if False, use `val_test_transform`.
        """
        self.df = pd.read_csv(csv_file)
        self.images_dir = images_dir
        self.train = train
        
        
        # # Print columns
        # ic(self.df.columns.tolist())

        # Verify that required columns exist
        required_cols = {
            'query_oct_newname',
            'second_oct_newname',
            'last_oct_newname',
            'query_prog_vf_oct'
        }
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing required columns in CSV: {missing}")

    def __len__(self):
        return len(self.df)

    def _load_image(self, filename: str, augment: bool = False):
        """
        Opens an image from `images_dir` and applies either train or val transforms.
        Args:
            filename (str): e.g. "first_123.jpg" or "second_123.jpg"
            augment (bool): If True and in training mode, apply `train_transform` to anchor/positive.
                            Otherwise, apply `val_test_transform`.
        """
        path = os.path.join('/home/fmedeiros/Downloads/2025_CODES/change_detection/data/images/', filename)
        img = Image.open(path).convert("RGB")

        if self.train and augment:
            # Only anchors/positives get augmentation; negatives always use val/test transforms
            return train_transform(img)
        else:
            return val_test_transform(img)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # 1) Anchor = first exam image
        anchor_filename = row['query_oct_newname']
        anchor_img = self._load_image(anchor_filename, augment=True)

        # 2) Determine positive/negative based on query_prog_vf_oct
        prog_flag = int(row['query_prog_vf_oct'])
        second_filename = row['second_oct_newname']
        last_filename = row['last_oct_newname']

        if prog_flag == 1:
            # last → positive, second → negative
            pos_filename = last_filename
            neg_filename = second_filename
        else:
            # second → positive, last → negative
            pos_filename = second_filename
            neg_filename = last_filename

        # 3) Load positive & negative images
        positive_img = self._load_image(pos_filename, augment=True)
        negative_img = self._load_image(neg_filename, augment=False)

        return anchor_img, positive_img, negative_img, prog_flag


def get_data(data_source=cfg.PATH_DF):
    """
    Reads the pairs CSV (e.g. 'pairs.csv') and splits it into train/val/test
    based on unique patient IDs ('query_maskedid'). Then writes three temporary
    CSVs (train_pairs.csv, val_pairs.csv, test_pairs.csv) alongside the original
    file and returns three PairTripletDataset instances.

    Args:
        data_source (str): Path to the pairs CSV (cfg.PATH_DF).

    Returns:
        train_dataset (PairTripletDataset)
        val_dataset   (PairTripletDataset)
        test_dataset  (PairTripletDataset)
    """
    # 1) Load full pairs DataFrame
    df = pd.read_csv(data_source)

    # 2) Determine unique patient IDs using 'query_maskedid'
    if 'query_maskedid' not in df.columns:
        raise KeyError("Expected column 'query_maskedid' in pairs CSV")
    unique_ids = df['query_maskedid'].unique()

    # 3) Shuffle and split 70% train, 20% val, 10% test
    np.random.seed(42)
    np.random.shuffle(unique_ids)
    n = len(unique_ids)
    n_train = int(n * cfg.TRAIN_PROP)
    n_val   = int(n * cfg.VAL_PROP)
    # Ensure test gets the remainder
    n_test  = n - n_train - n_val

    ids_train = unique_ids[:n_train]
    ids_val   = unique_ids[n_train : n_train + n_val]
    ids_test  = unique_ids[n_train + n_val :]

    # 4) Subset DataFrames
    df_train = df[df['query_maskedid'].isin(ids_train)].reset_index(drop=True)
    df_val   = df[df['query_maskedid'].isin(ids_val)].reset_index(drop=True)
    df_test  = df[df['query_maskedid'].isin(ids_test)].reset_index(drop=True)

    ic(len(ids_train), len(ids_val), len(ids_test))
    ic(len(df_train), len(df_val), len(df_test))

    # 5) Write temporary CSVs beside the original CSV
    base_dir = os.path.dirname(data_source)
    train_csv = os.path.join(base_dir, 'train_pairs.csv')
    val_csv   = os.path.join(base_dir, 'val_pairs.csv')
    test_csv  = os.path.join(base_dir, 'test_pairs.csv')

    df_train.to_csv(train_csv, index=False)
    df_val.to_csv(val_csv, index=False)
    df_test.to_csv(test_csv, index=False)

    # 6) Images directory (where first_*.jpg, second_*.jpg, last_*.jpg live)
    images_dir = os.path.join(cfg.PATH_DATA, 'images')

    # 7) Instantiate PairTripletDataset for each split
    train_dataset = TripletDataset(
        csv_file= train_csv,
        images_dir= images_dir,
        train=True
    )
    val_dataset = TripletDataset(
        csv_file= val_csv,
        images_dir= images_dir,
        train=False
    )
    test_dataset = TripletDataset(
        csv_file= test_csv,
        images_dir= images_dir,
        train=False
    )

    return train_dataset, val_dataset, test_dataset
