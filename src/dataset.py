from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
from src.config import IMAGES_DIR

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def build_transforms(train, mean=IMAGENET_MEAN, std=IMAGENET_STD, jitter=False):
    base = [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ]
    if train:
        augmentations = [transforms.RandomHorizontalFlip()]
        if jitter:
            augmentations.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1))
        base = augmentations + base
    return transforms.Compose(base)


class ForensicsDataset(Dataset):
    def __init__(self, manifest_csv, split, transform, root=IMAGES_DIR):
        df = pd.read_csv(manifest_csv)
        self.df = df[(df.split == split) & df.kept].reset_index(drop=True)
        self.root, self.transform = Path(root), transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image = Image.open(self.root / row['out_rel_path']).convert('RGB')
        tensor = self.transform(image)
        return tensor, int(row['class_idx'])


def make_dataloader(manifest_csv, split, batch_size, jitter=False, num_workers=2, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    train = split == 'train'
    dataset = ForensicsDataset(manifest_csv, split, build_transforms(train, mean, std, jitter))
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=num_workers, 
                      pin_memory=True)
