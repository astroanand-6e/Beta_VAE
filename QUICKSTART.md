# Quick Start Guide

## Setup (5 minutes)

### 1. Create Virtual Environment

```bash
cd /home/anand_dev/STUDY/Dev_Proj/VAE_Latent_Space_Interpolation

# Using venv
python3 -m venv venv
source venv/bin/activate

# OR using conda
conda create -n vae_mnist python=3.10 -y
conda activate vae_mnist
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## Training (10-15 minutes)

### Quick Training (5 epochs)

```bash
python src/train.py --epochs 5 --batch-size 128 --latent-dim 10
```

### Recommended Training (15 epochs)

```bash
python src/train.py --epochs 15 --batch-size 64 --latent-dim 20 --beta 0.5
```

### Full Training (Best quality, ~30 minutes)

```bash
python src/train.py --epochs 30 --batch-size 128 --latent-dim 20 --beta 1.0 --lr 0.001
```

## Precompute T-SNE (Optional but Recommended)

For faster app loading, precompute the T-SNE projection:

```bash
# For the trained model
python src/compute_tsne.py --model artifacts/vae_mnist_ld10.pt

# Or for a different latent dimension
python src/compute_tsne.py --model artifacts/vae_mnist_ld20.pt
```

This takes ~30-60 seconds but only needs to be done once. The result is saved as `*_tsne.npz`.

## Launch Interactive App

```bash
streamlit run app/streamlit_app.py
```

The app will automatically open in your browser at `http://localhost:8501`

**Note**: If you didn't precompute T-SNE, the app will compute it on first load (takes ~30-60 seconds, then cached).

## What You'll See

### Left Panel
- **Digit Selection**: Choose two digits to interpolate (e.g., 3 and 5)
- **Sample Selection**: Pick specific examples of each digit
- **Interpolation Slider**: Smoothly morph between digits
- **Interpolation Method**: Toggle between Linear and Spherical (SLERP)
- **Generated Image**: See the interpolated result

### Right Panel
- **T-SNE Visualization**: Interactive scatter plot of the latent space
- **Digit Clusters**: Different colors for each digit class (0-9)
- **Highlighted Points**: Red star for digit A, blue star for digit B
- **Interpolation Path**: Dashed line connecting the two selected digits

### Bottom Section
- **Interpolation Grid**: Generate multiple steps between digits
- **Model Info**: View training configuration and performance

## Tips

1. **First Launch**: T-SNE computation takes ~30-60 seconds (cached for subsequent runs)
2. **Explore Different Digits**: Try interpolating between similar (3→8) and dissimilar (0→1) digits
3. **Latent Dimension**: Higher dimensions (20-50) often give better quality but take longer to train
4. **Beta Parameter**: Lower beta (0.1-0.5) encourages disentanglement, higher (1.0-4.0) improves reconstruction
5. **Watch the T-SNE**: Notice how similar digits cluster together in the latent space

## Troubleshooting

### "No trained models found"
- Run training first: `python src/train.py`

### "Target size mismatch" error
- The model architecture has been fixed. If you see this, delete old checkpoints and retrain.

### T-SNE is slow
- This is normal on first run. It's cached afterwards.
- You can reduce `num_samples` in the app code (line 314) from 3000 to 1000.

### GPU not detected
- Install CUDA-compatible PyTorch: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
- Or train on CPU (slower but works): training will automatically use CPU if CUDA is unavailable

## Next Steps

### For GitHub/Blog
1. Train a good model (15-30 epochs)
2. Take screenshots of the Streamlit app
3. Record a GIF of the interpolation slider in action
4. Add screenshots to README

### For Experiments
1. Try different latent dimensions (2, 10, 20, 50)
2. Experiment with beta values (0.1, 0.5, 1.0, 4.0)
3. Compare linear vs spherical interpolation
4. Visualize latent space with 2D latent dim (no T-SNE needed!)

### For Blog Post
- Explain VAE architecture
- Show T-SNE visualization
- Demonstrate interpolation quality
- Compare different configurations
- Discuss latent space structure

