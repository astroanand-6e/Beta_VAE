"""Streamlit app for exploring VAE latent space interpolation."""
import sys
from pathlib import Path

# Add src directory to path
src_path = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(src_path))

import json
import numpy as np
import streamlit as st
import torch
from torchvision import datasets, transforms
from PIL import Image
import plotly.graph_objects as go
from sklearn.manifold import TSNE

from vae import ConvVAE


@st.cache_resource
def load_model(checkpoint_path, config_path, device):
    """Load the trained VAE model."""
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Create model
    model = ConvVAE(latent_dim=config['latent_dim'])
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, config


@st.cache_data
def load_mnist_test_data():
    """Load MNIST test dataset."""
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    return test_dataset


@st.cache_data
def load_or_compute_tsne(model_path, _model, _dataset, _device, num_samples=10000, perplexity=30):
    """
    Load precomputed T-SNE or compute it if not available.
    
    Args:
        model_path: Path to model file (used to find T-SNE file)
        _model: VAE model (underscore prefix to exclude from hashing)
        _dataset: MNIST dataset (underscore prefix to exclude from hashing)
        _device: Device to use (underscore prefix to exclude from hashing)
        num_samples: Number of samples to use (default: 3000)
        perplexity: T-SNE perplexity parameter (default: 30)
    
    Returns:
        tsne_coords: T-SNE coordinates (num_samples, 2)
        labels: Digit labels (num_samples,)
        latent_vectors: Original latent vectors (num_samples, latent_dim)
        indices: Dataset indices used (num_samples,)
    """
    # Check if precomputed T-SNE exists
    tsne_path = Path(model_path).parent / Path(model_path).name.replace('.pt', '_tsne.npz')
    
    if tsne_path.exists():
        st.info(f"Loading precomputed T-SNE from {tsne_path.name}...")
        data = np.load(str(tsne_path))
        return data['tsne_coords'], data['labels'], data['latent_vectors'], data['indices']
    
    # Otherwise, compute T-SNE on the fly
    st.warning("No precomputed T-SNE found. Computing now (this may take 30-60 seconds)...")
    st.info("💡 Tip: Run `python src/compute_tsne.py --model <model_path>` to precompute T-SNE")
    
    # Limit to num_samples for reasonable compute time
    num_samples = min(num_samples, len(_dataset))
    
    # Extract samples
    latent_vectors = []
    labels = []
    indices = []
    
    _model.eval()
    with torch.no_grad():
        for idx in range(num_samples):
            img, label = _dataset[idx]
            img_tensor = img.unsqueeze(0).to(_device)
            mu, _ = _model.encode(img_tensor)
            latent_vectors.append(mu.cpu().numpy().squeeze())
            labels.append(label)
            indices.append(idx)
    
    latent_vectors = np.array(latent_vectors)
    labels = np.array(labels)
    indices = np.array(indices)
    
    # Compute T-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=1000, random_state=42, verbose=0)
    tsne_coords = tsne.fit_transform(latent_vectors)
    
    return tsne_coords, labels, latent_vectors, indices


def get_digit_samples(dataset, digit, num_samples=10):
    """Get samples of a specific digit."""
    samples = []
    indices = []
    for idx, (img, label) in enumerate(dataset):
        if label == digit:
            samples.append(img)
            indices.append(idx)
            if len(samples) >= num_samples:
                break
    return samples, indices


def linear_interpolation(z1, z2, t):
    """Linear interpolation between two latent vectors."""
    return (1 - t) * z1 + t * z2


def slerp(p, q, t):
    """
    Spherical linear interpolation between two vectors.
    
    Args:
        p: First vector
        q: Second vector
        t: Interpolation parameter [0, 1]
    
    Returns:
        Interpolated vector
    """
    p_norm = p / (np.linalg.norm(p) + 1e-8)
    q_norm = q / (np.linalg.norm(q) + 1e-8)
    omega = np.arccos(np.clip(np.dot(p_norm, q_norm), -1.0, 1.0))
    
    if omega < 1e-6:
        # Vectors are very close, use linear interpolation
        return (1 - t) * p + t * q
    
    so = np.sin(omega)
    return (np.sin((1 - t) * omega) / so) * p + (np.sin(t * omega) / so) * q


def tensor_to_image(tensor):
    """Convert a tensor to PIL Image."""
    # tensor shape: (1, 28, 28) or (28, 28)
    if tensor.dim() == 3:
        tensor = tensor.squeeze(0)
    
    # Convert to numpy and scale to [0, 255]
    img_array = tensor.cpu().numpy()
    img_array = (img_array * 255).astype(np.uint8)
    
    # Create PIL image
    img = Image.fromarray(img_array, mode='L')
    return img


def create_tsne_scatter_plot(tsne_coords, labels, selected_idx_a, selected_idx_b, 
                             mu_a_np, mu_b_np, model, device, interpolation_method, 
                             num_interp_points=10):
    """
    Create a Plotly scatter plot of T-SNE projection with interpolation line.
    
    Args:
        tsne_coords: T-SNE coordinates (num_samples, 2)
        labels: Digit labels (num_samples,)
        selected_idx_a: Index of selected digit A in tsne_coords
        selected_idx_b: Index of selected digit B in tsne_coords
        mu_a_np: Latent vector of digit A
        mu_b_np: Latent vector of digit B
        model: VAE model
        device: Device
        interpolation_method: "Linear" or "Spherical (SLERP)"
        num_interp_points: Number of interpolation points to show
    
    Returns:
        Plotly figure
    """
    # Color palette for digits
    colors = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', 
              '#911eb4', '#46f0f0', '#f032e6', '#bcf60c', '#fabebe']
    
    fig = go.Figure()
    
    # Plot all digits with different colors
    for digit in range(10):
        mask = labels == digit
        fig.add_trace(go.Scatter(
            x=tsne_coords[mask, 0],
            y=tsne_coords[mask, 1],
            mode='markers',
            marker=dict(size=5, color=colors[digit], opacity=0.6),
            name=f'Digit {digit}',
            hovertemplate=f'Digit {digit}<br>x: %{{x:.2f}}<br>y: %{{y:.2f}}<extra></extra>'
        ))
    
    # Compute interpolation points in latent space
    t_values = np.linspace(0, 1, num_interp_points)
    interp_latents = []
    
    for t in t_values:
        if interpolation_method == "Linear":
            z_t = linear_interpolation(mu_a_np, mu_b_np, t)
        else:
            z_t = slerp(mu_a_np, mu_b_np, t)
        interp_latents.append(z_t)
    
    interp_latents = np.array(interp_latents)
    
    # Project interpolation points to T-SNE space (approximate)
    # Note: We can't directly project to T-SNE, so we'll just draw a line between the two points
    if selected_idx_a is not None and selected_idx_b is not None:
        # Draw line between selected points
        fig.add_trace(go.Scatter(
            x=[tsne_coords[selected_idx_a, 0], tsne_coords[selected_idx_b, 0]],
            y=[tsne_coords[selected_idx_a, 1], tsne_coords[selected_idx_b, 1]],
            mode='lines',
            line=dict(color='red', width=3, dash='dash'),
            name='Interpolation Path',
            showlegend=True
        ))
        
        # Highlight selected points
        fig.add_trace(go.Scatter(
            x=[tsne_coords[selected_idx_a, 0]],
            y=[tsne_coords[selected_idx_a, 1]],
            mode='markers',
            marker=dict(size=15, color='red', symbol='star', 
                       line=dict(color='darkred', width=2)),
            name='Selected A',
            hovertemplate='Selected Digit A<br>x: %{x:.2f}<br>y: %{y:.2f}<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=[tsne_coords[selected_idx_b, 0]],
            y=[tsne_coords[selected_idx_b, 1]],
            mode='markers',
            marker=dict(size=15, color='blue', symbol='star',
                       line=dict(color='darkblue', width=2)),
            name='Selected B',
            hovertemplate='Selected Digit B<br>x: %{x:.2f}<br>y: %{y:.2f}<extra></extra>'
        ))
    
    fig.update_layout(
        title='T-SNE Visualization of VAE Latent Space',
        xaxis_title='T-SNE Dimension 1',
        yaxis_title='T-SNE Dimension 2',
        hovermode='closest',
        height=600,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    return fig


def main():
    st.set_page_config(
        page_title="VAE Latent Space Interpolation",
        page_icon="🎨",
        layout="wide"
    )
    
    st.title("🎨 VAE Latent Space Interpolation on MNIST")
    st.markdown("""
    Explore the latent space of a Variational Autoencoder by interpolating between different digits.
    Select two digits and watch them morph smoothly into each other!
    """)
    
    # Sidebar for model selection and settings
    st.sidebar.header("Settings")
    
    # Device selection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    st.sidebar.info(f"Using device: {device}")
    
    # Model path
    artifacts_dir = Path(__file__).parent.parent / 'artifacts'
    model_files = list(artifacts_dir.glob('vae_mnist_ld*.pt'))
    
    if not model_files:
        st.error("No trained models found! Please train a model first using `python src/train.py`")
        st.stop()
    
    # Select model
    model_names = [f.name for f in model_files]
    selected_model = st.sidebar.selectbox("Select Model", model_names)
    
    # Load model
    model_path = artifacts_dir / selected_model
    config_path = artifacts_dir / selected_model.replace('.pt', '_config.json')
    
    try:
        model, config = load_model(str(model_path), str(config_path), device)
        st.sidebar.success(f"Model loaded! Latent dim: {config['latent_dim']}")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()
    
    # Load MNIST test data
    try:
        test_dataset = load_mnist_test_data()
        st.sidebar.success(f"MNIST test data loaded!")
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()
    
    # Load or compute T-SNE of latent space (using full test set: 10,000 samples)
    with st.spinner("Loading T-SNE projection of latent space..."):
        tsne_coords, tsne_labels, latent_vectors, tsne_indices = load_or_compute_tsne(
            str(model_path), model, test_dataset, device, num_samples=10000, perplexity=30
        )
    
    # Main interface - Two column layout
    st.header("VAE Latent Space Exploration")
    
    main_col1, main_col2 = st.columns([1, 1])
    
    # Left column: Digit selection and interpolation
    with main_col1:
        st.subheader("Select Digits to Interpolate")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Digit A")
            digit_a = st.selectbox("Select first digit", range(10), index=3, key='digit_a')
            samples_a, indices_a = get_digit_samples(test_dataset, digit_a, num_samples=10)
            
            if samples_a:
                sample_idx_a = st.selectbox(
                    "Select sample",
                    range(len(samples_a)),
                    format_func=lambda x: f"Sample {x+1}",
                    key='sample_a'
                )
                img_a = samples_a[sample_idx_a]
                dataset_idx_a = indices_a[sample_idx_a]
                st.image(tensor_to_image(img_a), caption=f"Digit {digit_a}", width=150)
            else:
                st.warning(f"No samples found for digit {digit_a}")
                st.stop()
        
        with col2:
            st.subheader("Digit B")
            digit_b = st.selectbox("Select second digit", range(10), index=5, key='digit_b')
            samples_b, indices_b = get_digit_samples(test_dataset, digit_b, num_samples=10)
            
            if samples_b:
                sample_idx_b = st.selectbox(
                    "Select sample",
                    range(len(samples_b)),
                    format_func=lambda x: f"Sample {x+1}",
                    key='sample_b'
                )
                img_b = samples_b[sample_idx_b]
                dataset_idx_b = indices_b[sample_idx_b]
                st.image(tensor_to_image(img_b), caption=f"Digit {digit_b}", width=150)
            else:
                st.warning(f"No samples found for digit {digit_b}")
                st.stop()
        
        # Interpolation settings
        st.subheader("Interpolation")
        
        interpolation_method = st.radio(
            "Interpolation method",
            ["Linear", "Spherical (SLERP)"],
            horizontal=True
        )
        
        # Encode images to latent space
        with torch.no_grad():
            img_a_tensor = img_a.unsqueeze(0).to(device)
            img_b_tensor = img_b.unsqueeze(0).to(device)
            
            mu_a, _ = model.encode(img_a_tensor)
            mu_b, _ = model.encode(img_b_tensor)
            
            mu_a_np = mu_a.cpu().numpy().squeeze()
            mu_b_np = mu_b.cpu().numpy().squeeze()
        
        # Slider for interpolation
        st.subheader("Interactive Interpolation")
        t = st.slider(
            "Interpolation parameter (0 = Digit A, 1 = Digit B)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )
        
        # Perform interpolation
        if interpolation_method == "Linear":
            z_interp = linear_interpolation(mu_a_np, mu_b_np, t)
        else:
            z_interp = slerp(mu_a_np, mu_b_np, t)
        
        # Decode interpolated latent vector
        with torch.no_grad():
            z_tensor = torch.from_numpy(z_interp).float().unsqueeze(0).to(device)
            recon_logits = model.decode(z_tensor)
            recon_img = torch.sigmoid(recon_logits).squeeze()
        
        # Display interpolated image
        st.image(
            tensor_to_image(recon_img),
            caption=f"Interpolated at t={t:.2f}",
            width=250
        )
    
    # Right column: T-SNE visualization
    with main_col2:
        st.subheader("Latent Space Visualization")
        
        # Find indices of selected samples in T-SNE data
        tsne_idx_a = np.where(tsne_indices == dataset_idx_a)[0]
        tsne_idx_b = np.where(tsne_indices == dataset_idx_b)[0]
        
        tsne_idx_a = tsne_idx_a[0] if len(tsne_idx_a) > 0 else None
        tsne_idx_b = tsne_idx_b[0] if len(tsne_idx_b) > 0 else None
        
        # Create and display T-SNE plot
        fig = create_tsne_scatter_plot(
            tsne_coords, tsne_labels, tsne_idx_a, tsne_idx_b,
            mu_a_np, mu_b_np, model, device, interpolation_method
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Grid visualization
    st.header("Interpolation Grid")
    
    num_steps = st.slider("Number of steps", min_value=5, max_value=20, value=10)
    
    if st.button("Generate Grid"):
        with st.spinner("Generating interpolation grid..."):
            t_values = np.linspace(0, 1, num_steps)
            grid_images = []
            
            with torch.no_grad():
                for t_val in t_values:
                    if interpolation_method == "Linear":
                        z_t = linear_interpolation(mu_a_np, mu_b_np, t_val)
                    else:
                        z_t = slerp(mu_a_np, mu_b_np, t_val)
                    
                    z_tensor = torch.from_numpy(z_t).float().unsqueeze(0).to(device)
                    recon_logits = model.decode(z_tensor)
                    recon_img = torch.sigmoid(recon_logits).squeeze()
                    grid_images.append(tensor_to_image(recon_img))
            
            # Display grid
            cols = st.columns(min(num_steps, 10))
            for idx, img in enumerate(grid_images):
                with cols[idx % len(cols)]:
                    st.image(img, caption=f"t={t_values[idx]:.2f}", use_container_width=True)
    
    # Additional information
    st.sidebar.markdown("---")
    st.sidebar.header("Model Information")
    st.sidebar.write(f"**Latent Dimension:** {config['latent_dim']}")
    st.sidebar.write(f"**Beta (β-VAE):** {config['beta']}")
    st.sidebar.write(f"**Best Epoch:** {config.get('best_epoch', 'N/A')}")
    st.sidebar.write(f"**Best Val Loss:** {config.get('best_val_loss', 'N/A'):.4f}")


if __name__ == '__main__':
    main()

