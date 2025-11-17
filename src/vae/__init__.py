"""VAE module for MNIST."""
from .model import ConvVAE
from .losses import vae_loss

__all__ = ['ConvVAE', 'vae_loss']

