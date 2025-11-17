# VAE Latent Space Interpolation on MNIST

🎨 **[Try the Live Demo →](https://betavaevizualisaton.streamlit.app/)**

Ever wondered what happens when you smoothly morph a handwritten "3" into a "5"? This project lets you explore exactly that! I've built a Variational Autoencoder (VAE) from scratch in PyTorch that learns to understand MNIST digits, and then created an interactive web app where you can play around with the model's "imagination" in real-time.

The coolest part? You can actually **see** how the model organizes all 10,000 test digits in its learned 20-dimensional space using T-SNE visualization. It's like having a map of how the AI "thinks" about numbers!

## 🎨 Live Demo

**Try it now!** [https://betavaevizualisaton.streamlit.app/](https://betavaevizualisaton.streamlit.app/)

No installation needed - just open the link and start exploring! The app includes a pre-trained model, so you can immediately start morphing digits and visualizing the latent space.

## What Makes This Special

This isn't just another VAE implementation - it's a complete exploration tool:

- 🎨 **Interactive Playground**: Morph between any two digits with a simple slider
- 🗺️ **Latent Space Map**: See how the model organizes digits using T-SNE visualization
- 🧪 **β-VAE**: Tunable parameter to balance between realistic images and organized latent space
- 🎯 **Real-time Updates**: Watch the interpolation path update as you change selections
- 📊 **Multiple Methods**: Try both linear and spherical interpolation to see the difference

## Project Structure

Here's how everything is organized - I tried to keep it clean and modular:

```
.
├── src/
│   ├── data.py              # Handles MNIST loading and preprocessing
│   ├── train.py             # Training script with all the CLI goodies
│   └── vae/
│       ├── model.py         # The VAE architecture itself
│       └── losses.py        # Loss functions (reconstruction + KL divergence)
├── app/
│   └── streamlit_app.py     # The interactive web interface
├── artifacts/               # Where trained models live
├── requirements.txt         # All the dependencies
└── README.md               # You're reading it!
```

## Getting Started

Let's get you up and running! This should take about 5 minutes.

### Step 1: Clone the Repository

```bash
git clone https://github.com/astroanand-6e/Beta_VAE.git
cd Beta_VAE
```

### Step 2: Set Up Your Environment

I recommend using conda to keep things clean. Create a new environment with Python 3.10.19:

```bash
conda create -n vae python=3.10.19 -y
conda activate vae
```

### Step 3: Install uv (Fast Package Installer)

We'll use `uv` for faster package installation - it's way quicker than pip:

```bash
pip install uv
```

### Step 4: Install Dependencies

Now let's install all the packages you'll need:

```bash
uv pip install -r requirements.txt
```

That's it! You're all set. 🎉

## How to Use

### Training Your Own Model

Want to train from scratch? Here's how:

**Quick start** (uses sensible defaults):
```bash
python src/train.py
```

**Customize everything** (recommended for better results):
```bash
python src/train.py --epochs 20 --batch-size 128 --latent-dim 20 --beta 0.5 --lr 0.001
```

**What each parameter does:**
- `--epochs`: How long to train (default: 10, but 15-20 gives better results)
- `--batch-size`: How many images at once (default: 128)
- `--latent-dim`: Size of the latent space (default: 10, but 20 is better)
- `--beta`: Controls the balance between reconstruction and regularization (default: 1.0, but 0.5 gives nicer clusters)
- `--lr`: Learning rate (default: 0.001)
- `--seed`: Random seed for reproducibility (default: 42)
- `--device`: CPU or GPU (default: auto-detects)

The trained model gets saved to `artifacts/vae_mnist_ld{latent_dim}.pt` along with its configuration file.

**Pro tip**: If you want to skip training, I've already included a pre-trained model in the repo! Just jump to the next section.

### Playing with the Interactive App

**Quick start**: Just visit [the live demo](https://betavaevizualisaton.streamlit.app/) - no installation needed!

**Or run locally**: Launch the Streamlit app on your machine:

```bash
streamlit run app/streamlit_app.py
```

The app will open in your browser automatically. Here's what you can do:

**Left Side - Interpolation Controls:**
- Pick any two digits (try 3 and 5 - they morph beautifully!)
- Choose specific examples of each digit
- Use the slider to smoothly interpolate between them
- Switch between linear and spherical (SLERP) interpolation
- Generate a grid showing multiple interpolation steps

**Right Side - Latent Space Visualization:**
- See all 10,000 test samples projected into 2D using T-SNE
- Each digit class has its own color
- Your selected digits are highlighted with stars
- The interpolation path is shown as a dashed line
- Zoom, pan, and hover to explore!

**Try this**: Select digit 3 and digit 8, then watch how the interpolation path goes through digit 5 in the T-SNE plot. It's fascinating how the model learned these relationships!

## How It All Works

Let me break down what's happening under the hood:

### 1. The VAE Architecture

Think of it like this:
- **Encoder**: Takes a digit image and compresses it into a 20-dimensional "code" (the latent space)
- **Latent Space**: This is where the magic happens - it's a compressed representation where similar digits are close together
- **Decoder**: Takes a point in latent space and reconstructs what digit it represents

The clever part? The encoder outputs not just one point, but a probability distribution (mean μ and variance σ²). This lets the model learn smooth, continuous representations.

### 2. The Loss Function

The model learns by minimizing two things:
- **Reconstruction Loss**: How well it can recreate the original image
- **KL Divergence**: How "normal" the latent space is (regularization)

The β parameter lets you control the trade-off:
- Low β (0.1-0.5): Better organized latent space, slightly blurrier images
- High β (2-4): Sharper images, but less organized space
- β = 0.5: Sweet spot (what I used!)

### 3. Interpolation Magic

When you move the slider:
1. We encode both digit images to their latent representations
2. We interpolate between those two points: `z(t) = (1-t)×z₁ + t×z₂`
3. We decode the interpolated point back to an image
4. You see a smooth morphing between the digits!

The T-SNE visualization shows this same path in 2D, so you can see how the interpolation travels through the latent space.

### 4. T-SNE Visualization

T-SNE takes the 20-dimensional latent space and squishes it down to 2D while trying to preserve which points are close together. It's like making a map of a high-dimensional city - you lose some details but can see the overall structure.

What's cool: You can see that digits with similar shapes (like 3, 5, and 8) cluster together, showing the model learned meaningful relationships!

## What You Can Do With This

Once everything is set up, here are some fun experiments:

- **Morph different digit pairs**: Try 0→6 (closing a loop), 1→7 (adding a line), 4→9 (similar shapes)
- **Compare interpolation methods**: Linear vs SLERP - see which gives smoother transitions
- **Explore the T-SNE plot**: Click around and see which digits cluster together
- **Generate grids**: Create a sequence showing the full morphing process
- **Understand the model**: See how the VAE organizes its understanding of digits

## Technical Deep Dive

For those who want the nitty-gritty details:

### Architecture Choices

I went with a convolutional architecture because:
- It's efficient for images (spatial structure matters)
- Standard approach for vision tasks
- Works great on MNIST's 28×28 images

The encoder uses 3 conv layers (1→32→64→128 channels) with stride 2 to compress the image. The decoder mirrors this with transposed convolutions, then crops to get exactly 28×28 output.

### Why β-VAE?

Standard VAEs have β=1, which is fine but doesn't give you control. By making β tunable, you can:
- Encourage better disentanglement (each latent dimension controls one thing)
- Balance reconstruction quality vs latent space organization
- Experiment with different trade-offs

I found β=0.5 works great for visualization - you get clear clusters in T-SNE while still having good image quality.

### T-SNE Parameters

I used:
- **Perplexity**: 30 (standard choice, balances local vs global structure)
- **Max iterations**: 1000 (enough for convergence)
- **Samples**: 10,000 (the full test set - why not show everything?)

The T-SNE computation takes about 1-2 minutes, but I've pre-computed it and included it in the repo so the app loads instantly!

## Research Background

This project implements ideas from two foundational papers:

**Variational Autoencoder (VAE)** - Kingma & Welling, 2013
```
The original paper that introduced VAEs. It's amazing how this 2013 paper 
is still so relevant today!
```

**β-VAE** - Higgins et al., 2017
```
Extended VAEs with the β parameter for better disentanglement. This is 
what makes the latent space so nicely organized!
```

Both papers are cited in the code and worth reading if you want to understand the theory behind this.

## What This Project Shows

I built this to demonstrate:

1. **Deep Learning Fundamentals**: Understanding generative models from the ground up
2. **PyTorch Skills**: Clean, modular code that's easy to understand and extend
3. **Interactive Visualization**: Making ML accessible and fun with Streamlit
4. **Complete ML Pipeline**: Training → Evaluation → Visualization → Deployment
5. **Research Implementation**: Faithfully implementing published papers
6. **Practical Engineering**: Pre-computation, caching, and optimization for real use

### Who Is This For?

- **Students**: Learn VAEs through hands-on exploration
- **Researchers**: Use as a baseline or starting point for experiments
- **Portfolio**: Shows ML engineering and visualization skills
- **Anyone curious**: Just want to see how AI "thinks" about numbers!

## Requirements

- **Python**: 3.8 or higher (I used 3.10.19)
- **GPU**: Optional but recommended - training takes ~30 minutes on GPU vs ~2 hours on CPU
- **RAM**: At least 4GB free (for loading the model and T-SNE data)

## Contributing

Found a bug? Have an idea for improvement? Want to add features?

I'd love your help! Feel free to:
- Open an issue describing what you found
- Submit a pull request with your changes
- Share ideas for new features

This is a learning project, so contributions of all kinds are welcome!

## License

MIT License - feel free to use this however you want! Just give credit if you use it in your own projects.

## Acknowledgments

Huge thanks to:

- **Kingma & Welling** (2013) - For the original VAE paper that started it all
- **Higgins et al.** (2017) - For β-VAE and the disentanglement ideas
- **Yann LeCun et al.** - For the MNIST dataset that makes this all possible
- **The open source community** - For PyTorch, Streamlit, Plotly, and all the amazing tools

## Questions?

If you run into any issues or have questions:
1. Check the existing GitHub issues
2. Open a new issue with details about your problem
3. Or just experiment and have fun!

Happy exploring! 🚀
