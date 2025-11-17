"""Loss functions for VAE training."""
import torch
import torch.nn.functional as F


def vae_loss(recon_logits, x, mu, logvar, beta=1.0):
    """
    Compute the VAE loss: reconstruction + beta * KL divergence.
    
    Args:
        recon_logits: Reconstruction logits from decoder (batch_size, 1, 28, 28)
        x: Original input images (batch_size, 1, 28, 28)
        mu: Mean of latent distribution (batch_size, latent_dim)
        logvar: Log variance of latent distribution (batch_size, latent_dim)
        beta: Weight for KL divergence term (default: 1.0)
        
    Returns:
        loss: Total loss (scalar)
        recon_loss: Reconstruction loss (scalar)
        kl_loss: KL divergence loss (scalar)
    """
    # Reconstruction loss: Binary Cross Entropy
    # Using BCEWithLogitsLoss for numerical stability
    # reduction='sum' then divide by batch_size for per-sample loss
    batch_size = x.size(0)
    recon_loss = F.binary_cross_entropy_with_logits(
        recon_logits, x, reduction='sum'
    ) / batch_size
    
    # KL divergence loss
    # KL(N(mu, sigma^2) || N(0, 1)) = 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    # = 0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    
    # Total loss with beta weighting
    loss = recon_loss + beta * kl_loss
    
    return loss, recon_loss, kl_loss


def reconstruction_loss(recon_logits, x):
    """
    Compute only the reconstruction loss.
    
    Args:
        recon_logits: Reconstruction logits from decoder (batch_size, 1, 28, 28)
        x: Original input images (batch_size, 1, 28, 28)
        
    Returns:
        recon_loss: Reconstruction loss (scalar)
    """
    batch_size = x.size(0)
    recon_loss = F.binary_cross_entropy_with_logits(
        recon_logits, x, reduction='sum'
    ) / batch_size
    return recon_loss


def kl_divergence(mu, logvar):
    """
    Compute KL divergence between latent distribution and standard normal.
    
    Args:
        mu: Mean of latent distribution (batch_size, latent_dim)
        logvar: Log variance of latent distribution (batch_size, latent_dim)
        
    Returns:
        kl_loss: KL divergence loss (scalar)
    """
    batch_size = mu.size(0)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    return kl_loss

