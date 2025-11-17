"""MNIST dataset and DataLoader utilities."""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_mnist_dataloaders(batch_size=128, val_split=0.1, data_dir='./data', num_workers=2):
    """
    Get MNIST train, validation, and test DataLoaders.
    
    Args:
        batch_size: Batch size for DataLoaders (default: 128)
        val_split: Fraction of training data to use for validation (default: 0.1)
        data_dir: Directory to store/load MNIST data (default: './data')
        num_workers: Number of workers for DataLoader (default: 2)
        
    Returns:
        train_loader: DataLoader for training set
        val_loader: DataLoader for validation set
        test_loader: DataLoader for test set
    """
    # Transform: Convert to tensor and normalize to [0, 1]
    # No additional normalization needed for BCE loss
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Download and load training data
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )
    
    # Split training data into train and validation
    train_size = int((1 - val_split) * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Load test data
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def get_mnist_test_loader(batch_size=128, data_dir='./data', num_workers=2):
    """
    Get only the MNIST test DataLoader (useful for inference).
    
    Args:
        batch_size: Batch size for DataLoader (default: 128)
        data_dir: Directory to store/load MNIST data (default: './data')
        num_workers: Number of workers for DataLoader (default: 2)
        
    Returns:
        test_loader: DataLoader for test set
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return test_loader


def get_digit_samples(dataset, digit, num_samples=10):
    """
    Get samples of a specific digit from the dataset.
    
    Args:
        dataset: MNIST dataset
        digit: Digit class to get (0-9)
        num_samples: Number of samples to retrieve
        
    Returns:
        samples: List of (image, label) tuples
    """
    samples = []
    for img, label in dataset:
        if label == digit:
            samples.append((img, label))
            if len(samples) >= num_samples:
                break
    return samples

