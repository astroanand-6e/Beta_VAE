"""Compute and save T-SNE projection of VAE latent space."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.manifold import TSNE
from torchvision import datasets, transforms
from tqdm import tqdm

from vae import ConvVAE


def compute_tsne(model_path, config_path, output_path, num_samples=10000, perplexity=30, device='auto'):
    """
    Compute T-SNE projection and save to file.
    
    Args:
        model_path: Path to trained VAE model
        config_path: Path to model config JSON
        output_path: Path to save T-SNE results
        num_samples: Number of samples to use (default: 3000)
        perplexity: T-SNE perplexity (default: 30)
        device: Device to use
    """
    # Set device
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)
    
    print(f'Using device: {device}')
    
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Load model
    print('Loading model...')
    model = ConvVAE(latent_dim=config['latent_dim'])
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Load MNIST test data
    print('Loading MNIST test dataset...')
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    # Limit samples
    num_samples = min(num_samples, len(test_dataset))
    print(f'Using {num_samples} samples')
    
    # Encode samples to latent space
    print('Encoding samples to latent space...')
    latent_vectors = []
    labels = []
    indices = []
    
    with torch.no_grad():
        for idx in tqdm(range(num_samples), desc='Encoding'):
            img, label = test_dataset[idx]
            img_tensor = img.unsqueeze(0).to(device)
            mu, _ = model.encode(img_tensor)
            latent_vectors.append(mu.cpu().numpy().squeeze())
            labels.append(label)
            indices.append(idx)
    
    latent_vectors = np.array(latent_vectors)
    labels = np.array(labels)
    indices = np.array(indices)
    
    print(f'Latent vectors shape: {latent_vectors.shape}')
    
    # Compute T-SNE
    print(f'Computing T-SNE (perplexity={perplexity}, max_iter=1000)...')
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=1000, random_state=42, verbose=1)
    tsne_coords = tsne.fit_transform(latent_vectors)
    
    print(f'T-SNE coordinates shape: {tsne_coords.shape}')
    
    # Save results
    print(f'Saving to {output_path}...')
    np.savez(
        output_path,
        tsne_coords=tsne_coords,
        labels=labels,
        latent_vectors=latent_vectors,
        indices=indices,
        latent_dim=config['latent_dim'],
        num_samples=num_samples,
        perplexity=perplexity
    )
    
    print(f'✓ T-SNE projection saved successfully!')
    print(f'  File: {output_path}')
    print(f'  Samples: {num_samples}')
    print(f'  Latent dim: {config["latent_dim"]}')
    print(f'  Perplexity: {perplexity}')


def main():
    parser = argparse.ArgumentParser(description='Compute T-SNE projection of VAE latent space')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--config', type=str, default=None, help='Path to model config (auto-detect if not provided)')
    parser.add_argument('--output', type=str, default=None, help='Output path for T-SNE results (auto-generate if not provided)')
    parser.add_argument('--num-samples', type=int, default=10000, help='Number of samples to use (default: 10000 - full test set)')
    parser.add_argument('--perplexity', type=int, default=30, help='T-SNE perplexity (default: 30)')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (default: auto)')
    
    args = parser.parse_args()
    
    # Auto-detect config path
    if args.config is None:
        model_path = Path(args.model)
        config_path = model_path.parent / model_path.name.replace('.pt', '_config.json')
        if not config_path.exists():
            print(f'Error: Config file not found at {config_path}')
            print('Please specify --config explicitly')
            return
    else:
        config_path = Path(args.config)
    
    # Auto-generate output path
    if args.output is None:
        model_path = Path(args.model)
        output_path = model_path.parent / model_path.name.replace('.pt', '_tsne.npz')
    else:
        output_path = Path(args.output)
    
    # Make sure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Compute T-SNE
    compute_tsne(
        model_path=args.model,
        config_path=str(config_path),
        output_path=str(output_path),
        num_samples=args.num_samples,
        perplexity=args.perplexity,
        device=args.device
    )


if __name__ == '__main__':
    main()

