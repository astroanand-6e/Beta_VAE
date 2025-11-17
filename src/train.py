"""Training script for VAE on MNIST."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.optim as optim
from tqdm import tqdm

from data import get_mnist_dataloaders
from vae import ConvVAE, vae_loss


def train_epoch(model, train_loader, optimizer, device, beta=1.0):
    """
    Train for one epoch.
    
    Args:
        model: VAE model
        train_loader: Training DataLoader
        optimizer: Optimizer
        device: Device to train on
        beta: Beta parameter for VAE loss
        
    Returns:
        avg_loss: Average total loss
        avg_recon_loss: Average reconstruction loss
        avg_kl_loss: Average KL loss
    """
    model.train()
    total_loss = 0
    total_recon_loss = 0
    total_kl_loss = 0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc='Training', leave=False)
    for batch_idx, (data, _) in enumerate(pbar):
        data = data.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        recon_logits, mu, logvar = model(data)
        loss, recon_loss, kl_loss = vae_loss(recon_logits, data, mu, logvar, beta)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Track losses
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_kl_loss += kl_loss.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'recon': f'{recon_loss.item():.4f}',
            'kl': f'{kl_loss.item():.4f}'
        })
    
    avg_loss = total_loss / num_batches
    avg_recon_loss = total_recon_loss / num_batches
    avg_kl_loss = total_kl_loss / num_batches
    
    return avg_loss, avg_recon_loss, avg_kl_loss


def validate(model, val_loader, device, beta=1.0):
    """
    Validate the model.
    
    Args:
        model: VAE model
        val_loader: Validation DataLoader
        device: Device to validate on
        beta: Beta parameter for VAE loss
        
    Returns:
        avg_loss: Average total loss
        avg_recon_loss: Average reconstruction loss
        avg_kl_loss: Average KL loss
    """
    model.eval()
    total_loss = 0
    total_recon_loss = 0
    total_kl_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for data, _ in val_loader:
            data = data.to(device)
            
            # Forward pass
            recon_logits, mu, logvar = model(data)
            loss, recon_loss, kl_loss = vae_loss(recon_logits, data, mu, logvar, beta)
            
            # Track losses
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    avg_recon_loss = total_recon_loss / num_batches
    avg_kl_loss = total_kl_loss / num_batches
    
    return avg_loss, avg_recon_loss, avg_kl_loss


def main():
    parser = argparse.ArgumentParser(description='Train VAE on MNIST')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train (default: 10)')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size (default: 128)')
    parser.add_argument('--latent-dim', type=int, default=10, help='Latent dimension (default: 10)')
    parser.add_argument('--beta', type=float, default=1.0, help='Beta parameter for beta-VAE (default: 1.0)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate (default: 1e-3)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--device', type=str, default='auto', help='Device to train on (default: auto)')
    parser.add_argument('--data-dir', type=str, default='./data', help='Data directory (default: ./data)')
    parser.add_argument('--save-dir', type=str, default='./artifacts', help='Save directory (default: ./artifacts)')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f'Using device: {device}')
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    print('Loading MNIST dataset...')
    train_loader, val_loader, test_loader = get_mnist_dataloaders(
        batch_size=args.batch_size,
        data_dir=args.data_dir
    )
    print(f'Train samples: {len(train_loader.dataset)}')
    print(f'Val samples: {len(val_loader.dataset)}')
    print(f'Test samples: {len(test_loader.dataset)}')
    
    # Create model
    print(f'\nInitializing VAE with latent dimension: {args.latent_dim}')
    model = ConvVAE(latent_dim=args.latent_dim).to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Number of trainable parameters: {num_params:,}')
    
    # Create optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    print(f'\nTraining for {args.epochs} epochs with beta={args.beta}...\n')
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        print(f'Epoch {epoch}/{args.epochs}')
        
        # Train
        train_loss, train_recon, train_kl = train_epoch(
            model, train_loader, optimizer, device, args.beta
        )
        
        # Validate
        val_loss, val_recon, val_kl = validate(
            model, val_loader, device, args.beta
        )
        
        # Print results
        print(f'  Train - Loss: {train_loss:.4f}, Recon: {train_recon:.4f}, KL: {train_kl:.4f}')
        print(f'  Val   - Loss: {val_loss:.4f}, Recon: {val_recon:.4f}, KL: {val_kl:.4f}')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            
            # Save model checkpoint
            model_path = os.path.join(args.save_dir, f'vae_mnist_ld{args.latent_dim}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'latent_dim': args.latent_dim,
                'beta': args.beta,
            }, model_path)
            
            # Save config
            config_path = os.path.join(args.save_dir, f'vae_mnist_ld{args.latent_dim}_config.json')
            config = {
                'latent_dim': args.latent_dim,
                'beta': args.beta,
                'epochs': args.epochs,
                'batch_size': args.batch_size,
                'lr': args.lr,
                'best_epoch': epoch,
                'best_val_loss': val_loss,
            }
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            
            print(f'  >>> Saved best model (val_loss: {val_loss:.4f})')
        
        print()
    
    print(f'Training complete! Best validation loss: {best_val_loss:.4f}')
    print(f'Model saved to: {model_path}')
    print(f'Config saved to: {config_path}')


if __name__ == '__main__':
    main()

