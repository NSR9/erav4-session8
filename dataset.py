import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


class CIFAR100Dataset:
    """
    CIFAR-100 Dataset with Albumentations augmentation
    """
    
    def __init__(self, root='./data', train=True, download=True):
        self.root = root
        self.train = train
        self.download = download
        
        # OLD CODE: CIFAR-10 mean and std for normalization
        # NEW CODE: CIFAR-100 mean and std for normalization
        self.mean = [0.5071, 0.4867, 0.4408]
        self.std = [0.2675, 0.2565, 0.2761]
        
        # Create transforms
        self.transform = self._get_transforms()
        
        # Load dataset
        self.dataset = self._load_dataset()
        
    def _get_transforms(self):
        """Get data augmentation transforms using Albumentations"""
        
        if self.train:
            # OLD CODE: Training transforms with augmentation for CIFAR-10
            # NEW CODE: Training transforms with augmentation for CIFAR-100
            transform = A.Compose([
                # Horizontal flip
                A.HorizontalFlip(p=0.5),
                
                # Shift, scale, and rotate
                A.ShiftScaleRotate(
                    shift_limit=0.1,      # 10% shift
                    scale_limit=0.1,      # 10% scale
                    rotate_limit=15,      # 15 degrees rotation
                    p=0.5
                ),
                
                # Coarse dropout
                A.CoarseDropout(
                    max_holes=5,
                    max_height=5,
                    max_width=5,
                    min_holes=1,
                    min_height=5,
                    min_width=5,
                    fill_value=0,  # Fill with 0 (black)
                    p=0.3
                ),
                
                # Normalize
                A.Normalize(mean=self.mean, std=self.std),
                
                # Convert to tensor
                ToTensorV2()
            ])
        else:
            # OLD CODE: Validation transforms (no augmentation) for CIFAR-10
            # NEW CODE: Validation transforms (no augmentation) for CIFAR-100
            transform = A.Compose([
                A.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
            
        return transform
    
    def _load_dataset(self):
        """Load CIFAR-100 dataset"""
        # OLD CODE: Load raw CIFAR-10 dataset
        # NEW CODE: Load raw CIFAR-100 dataset
        dataset = torchvision.datasets.CIFAR100(
            root=self.root,
            train=self.train,
            download=self.download
        )
        
        return dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        """Get item with custom transform"""
        image, label = self.dataset[idx]
        
        # Convert PIL to numpy array
        image = np.array(image)
        
        # Apply albumentations transform
        transformed = self.transform(image=image)
        image = transformed['image']
        
        return image, label


def get_data_loaders(batch_size=128, num_workers=4, root='./data'):
    """
    Get training and validation data loaders for CIFAR-100
    
    Args:
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        root: Root directory for dataset
    
    Returns:
        train_loader, val_loader: Data loaders for training and validation
    """
    
    # OLD CODE: Create datasets for CIFAR-10
    # NEW CODE: Create datasets for CIFAR-100
    train_dataset = CIFAR100Dataset(root=root, train=True, download=True)
    val_dataset = CIFAR100Dataset(root=root, train=False, download=True)
    
    # OLD CODE: pin_memory=True
    # NEW CODE: Disable pin_memory for MPS compatibility (Apple GPU)
    import torch
    pin_memory = not (torch.backends.mps.is_available() and torch.backends.mps.is_built())
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, val_loader


def get_class_names():
    """Get CIFAR-100 class names"""
    # OLD CODE: CIFAR-10 class names
    # NEW CODE: CIFAR-100 class names (100 classes)
    return [
        'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
        'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
        'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
        'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
        'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
        'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
        'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
        'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
        'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
        'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose',
        'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
        'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
        'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
        'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman',
        'worm'
    ]


if __name__ == "__main__":
    # Test the dataset
    print("Testing CIFAR-100 dataset with Albumentations...")
    
    # Get data loaders
    train_loader, val_loader = get_data_loaders(batch_size=4, num_workers=0)
    
    # Test training loader
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Get a batch
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}")
        print(f"Labels: {labels}")
        print(f"Image range: [{images.min():.3f}, {images.max():.3f}]")
        break
    
    # Test class names
    class_names = get_class_names()
    print(f"Number of classes: {len(class_names)}")
    print(f"First 10 classes: {class_names[:10]}")
    
    print("Dataset test completed successfully!")

