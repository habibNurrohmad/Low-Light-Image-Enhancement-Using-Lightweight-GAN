import os
from glob import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

def _sorted_glob(pattern):
    return sorted(glob(pattern))

class LoLIStreetPaired(Dataset):
    """
    Expects:
      Train/low/*.jpg  and Train/high/*.jpg
      Val/low/*.jpg    and Val/high/*.jpg
      Test/*.jpg (optional paired not provided -> inference only)
    """
    def __init__(self, root, split="Train", img_size=256):
        self.root = root
        self.split = split

        if split in ["Train", "Val"]:
            low_dir = os.path.join(root, split, "low")
            high_dir = os.path.join(root, split, "high")

            self.low_paths = _sorted_glob(os.path.join(low_dir, "*.jpg"))
            self.high_paths = _sorted_glob(os.path.join(high_dir, "*.jpg"))
            assert len(self.low_paths) == len(self.high_paths), "low/high count mismatch"

        else:
            # Test folder contains only images
            test_dir = os.path.join(root, "Test")
            self.low_paths = _sorted_glob(os.path.join(test_dir, "*.jpg"))
            self.high_paths = None

        self.tf = T.Compose([
            T.Resize((img_size, img_size), antialias=True),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.low_paths)

    def __getitem__(self, idx):
        low_path = self.low_paths[idx]
        low = Image.open(low_path).convert("RGB")
        low = self.tf(low)

        if self.high_paths is None:
            return {"low": low, "high": None, "name": os.path.basename(low_path)}

        high_path = self.high_paths[idx]
        high = Image.open(high_path).convert("RGB")
        high = self.tf(high)

        return {
            "low": low,
            "high": high,
            "name": os.path.basename(low_path)
        }
