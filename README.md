# VAE Latent Space Interpolation on MNIST

A PyTorch implementation of a Variational Autoencoder (VAE) trained on MNIST digits, with an interactive Streamlit interface for exploring latent space interpolations between different digits.

## Features

- **Convolutional VAE**: Efficient encoder-decoder architecture with configurable latent dimensions
- **β-VAE Support**: Adjustable β parameter for controlling KL divergence weight
- **Interactive UI**: Streamlit app with slider for smooth interpolation between digits
- **T-SNE Visualization**: Interactive scatter plot showing the latent space structure
- **Multiple Interpolation Methods**: Linear and spherical (slerp) interpolation
- **Real-time Updates**: Visual feedback with highlighted interpolation paths
- **Flexible Training**: CLI arguments for hyperparameter tuning

## Project Structure

```
.
├── src/
│   ├── data.py              # MNIST dataset and DataLoaders
│   ├── train.py             # Training script with CLI
│   └── vae/
│       ├── model.py         # ConvVAE implementation
│       └── losses.py        # Reconstruction + KL loss
├── app/
│   └── streamlit_app.py     # Interactive interpolation UI
├── artifacts/               # Saved model checkpoints
├── requirements.txt
└── README.md
```

## Setup

1. **Clone/Navigate to the project directory**:
```bash
cd /home/anand_dev/STUDY/Dev_Proj/VAE_Latent_Space_Interpolation
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Usage

### Training the VAE

Train the model with default parameters:
```bash
python src/train.py
```

Or customize training parameters:
```bash
python src/train.py --epochs 20 --batch-size 128 --latent-dim 10 --beta 1.0 --lr 0.001
```

**Available arguments**:
- `--epochs`: Number of training epochs (default: 10)
- `--batch-size`: Batch size for training (default: 128)
- `--latent-dim`: Dimensionality of latent space (default: 10)
- `--beta`: β parameter for β-VAE (default: 1.0)
- `--lr`: Learning rate (default: 0.001)
- `--seed`: Random seed (default: 42)
- `--device`: Device to train on (default: auto-detect)

The trained model will be saved to `artifacts/vae_mnist_ld{latent_dim}.pt` along with a config file.

### Interactive Interpolation

Launch the Streamlit app:
```bash
streamlit run app/streamlit_app.py
```

The app allows you to:
- Select two different digits (e.g., 3 and 5)
- Choose specific examples or randomize
- Interpolate between them using a slider
- Toggle between linear and spherical interpolation
- View interpolation grids with multiple steps
- **Visualize the latent space** with an interactive T-SNE scatter plot
- See highlighted interpolation paths between selected digits
- Explore digit clusters in the learned latent representation

## How It Works

1. **VAE Architecture**:
   - Encoder: Convolutional layers → Latent space (μ, log σ²)
   - Decoder: Transposed convolutions from latent vector → Reconstructed image
   - Reparameterization trick for backpropagation through stochastic sampling

2. **Loss Function**:
   - Reconstruction loss: Binary Cross-Entropy
   - KL divergence: Regularizes latent space to match standard normal distribution
   - Total loss = Reconstruction + β × KL

3. **Interpolation**:
   - Encode two digit images to their latent representations
   - Interpolate in latent space: `z(t) = (1-t)×z₁ + t×z₂`
   - Decode interpolated latent vector to generate intermediate images

4. **Latent Space Visualization**:
   - Encode test samples to latent space (using mean μ, deterministic)
   - Apply T-SNE dimensionality reduction to project to 2D
   - Create interactive Plotly scatter plot with digit-specific colors
   - Highlight selected samples and draw interpolation path

## Examples

After training, you can:
- Morph a "3" into a "5" smoothly
- Explore the continuous latent space
- Visualize digit clusters in the T-SNE projection
- Understand how the VAE organizes different digit classes
- See the interpolation path in both image space and latent space

## Implementation Details

This project implements the **Variational Autoencoder (VAE)** architecture, a powerful generative model that learns a probabilistic latent representation of data.

### Key Innovations

- **Reparameterization Trick**: Enables backpropagation through stochastic sampling
- **β-VAE**: Adds a weight β to the KL term for better disentanglement
- **Convolutional Architecture**: Efficient spatial feature extraction for images
- **T-SNE Projection**: Visualizes high-dimensional latent space in 2D

## Citation

This implementation is based on the following papers:

**Variational Autoencoder (VAE)**:
```
@article{kingma2013auto,
  title={Auto-Encoding Variational Bayes},
  author={Kingma, Diederik P and Welling, Max},
  journal={arXiv preprint arXiv:1312.6114},
  year={2013}
}
```

**β-VAE**:
```
@inproceedings{higgins2017beta,
  title={beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework},
  author={Higgins, Irina and Matthey, Loic and Pal, Arka and Burgess, Christopher and Glorot, Xavier and Botvinick, Matthew and Mohamed, Shakir and Lerchner, Alexander},
  booktitle={International Conference on Learning Representations},
  year={2017}
}
```

## Project Showcase

This project demonstrates:

1. **Deep Learning Fundamentals**: Implementation of a generative model from scratch
2. **PyTorch Proficiency**: Clean, modular code with proper model architecture
3. **Interactive Visualization**: Streamlit app with real-time updates and Plotly charts
4. **Machine Learning Pipeline**: Training, evaluation, inference, and visualization
5. **Latent Space Understanding**: T-SNE projection reveals learned representations
6. **Research Implementation**: Faithful implementation of published research papers

### Use Cases

- **Educational**: Understanding VAEs and latent space interpolation
- **Research**: Baseline for generative modeling experiments
- **Portfolio**: Demonstrates ML engineering and visualization skills
- **Blog Content**: Rich visual content for technical writing

## Requirements

- Python 3.8+
- CUDA-capable GPU (optional, but recommended for faster training)

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

## License

MIT License

## Acknowledgments

- Original VAE paper by Kingma & Welling (2013)
- β-VAE by Higgins et al. (2017)
- MNIST dataset by Yann LeCun et al.

