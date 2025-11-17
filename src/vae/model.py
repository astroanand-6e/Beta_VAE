"""Convolutional VAE for MNIST."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvVAE(nn.Module):
    """Convolutional Variational Autoencoder for MNIST (28x28 images)."""
    
    def __init__(self, latent_dim=10):
        """
        Initialize the ConvVAE.
        
        Args:
            latent_dim: Dimensionality of the latent space (default: 10)
        """
        super(ConvVAE, self).__init__()
        self.latent_dim = latent_dim
        
        # Encoder: 28x28x1 -> latent_dim
        # Conv layers
        self.enc_conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)  # 28x28 -> 14x14
        self.enc_conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # 14x14 -> 7x7
        self.enc_conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)  # 7x7 -> 4x4
        
        # Flatten: 128 * 4 * 4 = 2048
        self.flatten_dim = 128 * 4 * 4
        
        # Latent space projections
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)
        
        # Decoder: latent_dim -> 28x28x1
        self.fc_decode = nn.Linear(latent_dim, self.flatten_dim)
        
        # Transposed conv layers - carefully sized to output 28x28
        # Formula: out = (in - 1) * stride - 2*padding + kernel_size + output_padding
        self.dec_conv1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)  # 4x4 -> 8x8
        self.dec_conv2 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)  # 8x8 -> 16x16
        self.dec_conv3 = nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1)  # 16x16 -> 32x32, then crop to 28x28
        
    def encode(self, x):
        """
        Encode input to latent parameters.
        
        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28)
            
        Returns:
            mu: Mean of latent distribution (batch_size, latent_dim)
            logvar: Log variance of latent distribution (batch_size, latent_dim)
        """
        # Convolutional encoding
        h = F.relu(self.enc_conv1(x))
        h = F.relu(self.enc_conv2(h))
        h = F.relu(self.enc_conv3(h))
        
        # Flatten
        h = h.view(-1, self.flatten_dim)
        
        # Project to latent parameters
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick: z = mu + sigma * epsilon
        
        Args:
            mu: Mean of latent distribution (batch_size, latent_dim)
            logvar: Log variance of latent distribution (batch_size, latent_dim)
            
        Returns:
            z: Sampled latent vector (batch_size, latent_dim)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        """
        Decode latent vector to image logits.
        
        Args:
            z: Latent vector (batch_size, latent_dim)
            
        Returns:
            recon_logits: Reconstruction logits (batch_size, 1, 28, 28)
        """
        # Project and reshape
        h = self.fc_decode(z)
        h = h.view(-1, 128, 4, 4)
        
        # Transposed convolutions
        h = F.relu(self.dec_conv1(h))  # 4x4 -> 8x8
        h = F.relu(self.dec_conv2(h))  # 8x8 -> 16x16
        h = self.dec_conv3(h)  # 16x16 -> 32x32
        
        # Crop to 28x28 (center crop or slice)
        recon_logits = h[:, :, 2:30, 2:30]  # Crop from 32x32 to 28x28
        
        return recon_logits
    
    def forward(self, x):
        """
        Forward pass through the VAE.
        
        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28)
            
        Returns:
            recon_logits: Reconstruction logits (batch_size, 1, 28, 28)
            mu: Mean of latent distribution (batch_size, latent_dim)
            logvar: Log variance of latent distribution (batch_size, latent_dim)
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_logits = self.decode(z)
        return recon_logits, mu, logvar
    
    def sample(self, num_samples, device='cpu'):
        """
        Sample from the prior and generate images.
        
        Args:
            num_samples: Number of samples to generate
            device: Device to use
            
        Returns:
            samples: Generated images (num_samples, 1, 28, 28)
        """
        z = torch.randn(num_samples, self.latent_dim).to(device)
        with torch.no_grad():
            samples = torch.sigmoid(self.decode(z))
        return samples

