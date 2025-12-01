import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config.config import Config

def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize(Config.INPUT_SIZE),
            transforms.RandomCrop(Config.INPUT_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(Config.MEAN, Config.STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(Config.INPUT_SIZE),
            transforms.CenterCrop(Config.INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(Config.MEAN, Config.STD)
        ])

def create_dataloader(data_dir, split='train', batch_size=None, num_workers=None, shuffle=True):
    batch_size = batch_size or Config.BATCH_SIZE
    num_workers = num_workers or Config.NUM_WORKERS
    
    transform = get_transforms(train=(split == 'train'))
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    
    loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': num_workers,
        'pin_memory': Config.PIN_MEMORY,
    }
    
    if num_workers > 0:
        loader_kwargs['persistent_workers'] = Config.PERSISTENT_WORKERS
        loader_kwargs['prefetch_factor'] = Config.PREFETCH_FACTOR
    
    return DataLoader(dataset, **loader_kwargs)
