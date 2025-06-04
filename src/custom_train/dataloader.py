import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from icecream import ic
import os
import pandas as pd
import config as cfg

# ** Define Augmentations for Training**
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomRotation(degrees=30),  # Random rotation ±30°
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Adjust brightness/contrast
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ** Define Transformations for Validation & Test (No Augmentation)**
val_test_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ImageRegressionDataset(Dataset):
    def __init__(self, data_list, transform=None):
        """
        Image Regression Dataset.

        Args:
            data_list (list): List of dictionaries where each dictionary contains:
                              - "path": Path to the image file.
                              - "target": Regression target (a numerical value).
            transform (torchvision.transforms, optional): Transformations to apply to the image.
        """
        self.data = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = self.data[index]
        image = Image.open(sample["fullpath_cropped"]).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        else:
            image = val_test_transform(image)
            
        target = torch.tensor(sample["rnflmean_g_norm"], dtype=torch.float32)
        return image, target


def get_data(data_source=cfg.PATH_DF):
    df = pd.read_csv(data_source)
    
    # Slice just the first 1000 rows for testing
    # df = df.iloc[:1000]
    
    records = df.to_dict(orient="records")
    train_records = [r for r in records if r["set1"].strip().lower() == "train"]
    val_records = [r for r in records if r["set1"].strip().lower() == "val"]
    test_records = [r for r in records if r["set1"].strip().lower() == "test"]

    data_train = ImageRegressionDataset(train_records, transform=train_transform)
    data_val = ImageRegressionDataset(val_records, transform=val_test_transform)
    data_test = ImageRegressionDataset(test_records, transform=val_test_transform)
  
    
    return data_train, data_val, data_test
