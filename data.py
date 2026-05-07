"""
Synthetic Dataset Generators for fSGM on S2
=============================================
Three datasets for validating geometric integrity and fractional dynamics:

1. Spherical Spiral (Loxodrome) — tests geometric integrity near poles
2. Tetrahedral vMF Mixture — tests mode capture and separation
3. fBM Trajectory on S2 — tests fractional dynamics self-consistency
"""

import torch
import torch.nn.functional as F
import numpy as np
from geometry import (
    exp_map, project_tangent, sample_uniform_sphere, geodesic_distance
)


def generate_spiral(n_points=2000, k=5, noise_std=0.02, device='cpu',
                     dtype=torch.float64):
    """
    Generate points along a spherical spiral (loxodrome) with tangent-space noise.
    
    Parametrization by theta in [delta, pi-delta]:
      x(theta) = (sin(theta)cos(k*theta), sin(theta)sin(k*theta), cos(theta))
    
    Noise is added as isotropic Gaussian in the tangent space, then projected
    back to S2 via the exponential map.
    
    Args:
        n_points: Number of points to generate
        k: Number of spiral turns
        noise_std: Standard deviation of tangent-space noise
        device: torch device
        dtype: torch dtype
    Returns:
        points: (n_points, 3) on S2
    """
    # Avoid exact poles where sin(theta) = 0
    delta = 0.05
    theta = np.linspace(delta, np.pi - delta, n_points)
    
    x = np.sin(theta) * np.cos(k * theta)
    y = np.sin(theta) * np.sin(k * theta)
    z = np.cos(theta)
    
    points = np.stack([x, y, z], axis=-1)  # (n_points, 3)
    points = torch.tensor(points, device=device, dtype=dtype)
    points = F.normalize(points, dim=-1)
    
    if noise_std > 0:
        # Add isotropic tangent-space noise
        noise_ambient = torch.randn_like(points) * noise_std
        noise_tangent = project_tangent(points, noise_ambient)
        points = exp_map(points, noise_tangent)
    
    return points


def _sample_vmf(mu, kappa, n, dtype=torch.float64):
    """
    Sample from von Mises-Fisher distribution on S2 using Wood (1994) algorithm.
    
    The vMF distribution on S^{p-1} with mean direction mu and concentration kappa
    has density proportional to exp(kappa * mu^T x).
    
    Args:
        mu: Mean direction, shape (3,)
        kappa: Concentration parameter (scalar, > 0)
        n: Number of samples
        dtype: torch dtype
    Returns:
        samples: (n, 3) on S2
    """
    # Dimension p = 3 (S^2 is (p-1)-dimensional)
    p = 3
    mu = mu.cpu().numpy() if isinstance(mu, torch.Tensor) else np.array(mu)
    mu = mu / np.linalg.norm(mu)
    
    # Wood's algorithm for sampling vMF
    # Step 1: Sample w from the marginal density on [-1, 1]
    # using rejection sampling
    b = (-2 * kappa + np.sqrt(4 * kappa**2 + (p - 1)**2)) / (p - 1)
    x0 = (1 - b) / (1 + b)
    c = kappa * x0 + (p - 1) * np.log(1 - x0**2)
    
    w_samples = []
    while len(w_samples) < n:
        # Over-sample to reduce loop iterations
        batch = max(n * 2, 1000)
        z = np.random.beta((p - 1) / 2, (p - 1) / 2, size=batch)
        w = (1 - (1 + b) * z) / (1 - (1 - b) * z)
        u = np.random.uniform(0, 1, size=batch)
        accept = kappa * w + (p - 1) * np.log(1 - x0 * w) - c >= np.log(u)
        w_samples.extend(w[accept].tolist())
    
    w = np.array(w_samples[:n])  # (n,)
    
    # Step 2: Sample uniformly on the (p-2)-sphere (circle for p=3)
    phi = np.random.uniform(0, 2 * np.pi, size=n)
    v = np.stack([np.cos(phi), np.sin(phi)], axis=-1)  # (n, 2)
    
    # Step 3: Combine: x = sqrt(1 - w^2) * v + w * e_p
    # where e_p is the "north pole" [0, 0, 1]
    sqrt_factor = np.sqrt(np.maximum(1 - w**2, 0))
    samples_np = np.zeros((n, 3))
    samples_np[:, 0] = sqrt_factor * v[:, 0]
    samples_np[:, 1] = sqrt_factor * v[:, 1]
    samples_np[:, 2] = w
    
    # Step 4: Rotate from north pole to mu
    # Build rotation matrix that maps [0, 0, 1] to mu
    e3 = np.array([0.0, 0.0, 1.0])
    if np.abs(np.dot(mu, e3) - 1.0) < 1e-10:
        # mu is already the north pole
        R = np.eye(3)
    elif np.abs(np.dot(mu, e3) + 1.0) < 1e-10:
        # mu is the south pole
        R = np.diag([1.0, -1.0, -1.0])
    else:
        # General rotation via Rodrigues' formula
        v_cross = np.cross(e3, mu)
        s = np.linalg.norm(v_cross)
        c_val = np.dot(e3, mu)
        vx = np.array([
            [0, -v_cross[2], v_cross[1]],
            [v_cross[2], 0, -v_cross[0]],
            [-v_cross[1], v_cross[0], 0]
        ])
        R = np.eye(3) + vx + vx @ vx * (1 - c_val) / (s**2)
    
    samples_np = (R @ samples_np.T).T  # (n, 3)
    
    # Normalize for safety
    samples_np = samples_np / np.linalg.norm(samples_np, axis=-1, keepdims=True)
    
    return torch.tensor(samples_np, dtype=dtype)


def generate_vmf_mixture(n_points=2000, kappa=50.0, device='cpu',
                          dtype=torch.float64):
    """
    Generate a mixture of 4 vMF distributions centered at the vertices
    of a regular tetrahedron inscribed in S2.
    
    Args:
        n_points: Total number of points
        kappa: Concentration parameter (higher = tighter clusters)
        device: torch device
        dtype: torch dtype
    Returns:
        points: (n_points, 3) on S2
    """
    # Regular tetrahedron vertices on S2
    # Using the standard embedding:
    tet_vertices = np.array([
        [1, 1, 1],
        [1, -1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
    ], dtype=np.float64)
    tet_vertices = tet_vertices / np.linalg.norm(tet_vertices, axis=-1, keepdims=True)
    
    # Equal mixture: n_points / 4 per component
    n_per = n_points // 4
    remainders = n_points - 4 * n_per
    
    all_samples = []
    for i in range(4):
        n_i = n_per + (1 if i < remainders else 0)
        samples = _sample_vmf(tet_vertices[i], kappa, n_i, dtype=dtype)
        all_samples.append(samples)
    
    points = torch.cat(all_samples, dim=0).to(device)
    
    # Shuffle
    perm = torch.randperm(points.shape[0])
    return points[perm]


def generate_fbm_trajectory(n_points=2000, H=0.85, K=3, r=2.0, T_sim=5.0,
                             dt=0.001, device='cpu', dtype=torch.float64):
    """
    Generate points from a fractional Brownian motion trajectory on S2.
    
    Simulates the forward SDE with MA-fBM noise and samples discrete points
    from the trajectory. The trajectory exhibits fractal clustering consistent
    with Hurst index H.
    
    Args:
        n_points: Number of discrete points to sample from trajectory
        H: Hurst index for the fBM
        K: Number of OU augmenting processes
        r: Speed ratio
        T_sim: Total simulation time (longer → more trajectory to sample from)
        dt: Euler-Maruyama step size
        device: torch device
        dtype: torch dtype
    Returns:
        points: (n_points, 3) on S2
    """
    from fractional import FractionalConfig, FractionalCovariance
    
    # Setup fractional covariance for computing omega, gammas
    frac_config = FractionalConfig(H=H, K=K, r=r, T=T_sim)
    frac_cov = FractionalCovariance(frac_config)
    
    gammas = frac_cov.gammas
    omega = frac_cov.omega
    omega_bar = frac_cov.omega_bar
    
    n_steps = int(T_sim / dt)
    sqrt_dt = np.sqrt(dt)
    
    # Initialize
    x = np.array([0.0, 0.0, 1.0])  # Start at north pole
    x = x / np.linalg.norm(x)
    Y = np.zeros((K, 3))  # OU processes
    
    trajectory = [x.copy()]
    
    for step in range(n_steps):
        # Standard Brownian increments (shared across OU processes)
        dW = np.random.randn(3) * sqrt_dt
        
        # Update OU processes: dY^k = -gamma_k Y^k dt + dW
        for k in range(K):
            Y[k] += -gammas[k] * Y[k] * dt + dW
        
        # Compute projected noise for manifold: sum_k omega_k * P_x(dY^k)
        # In Ito form the drift on S2 includes: -omega_bar^2 * x * dt
        # and the diffusion is omega_bar * P_x dW
        P_x = np.eye(3) - np.outer(x, x)
        
        # Stratonovich drift contribution from curvature
        drift = -omega_bar**2 * x * dt
        
        # Diffusion
        diff = omega_bar * P_x @ dW
        
        # Combined tangent vector
        v = drift + diff
        
        # Tangent component only
        v = P_x @ v
        
        # Exponential map (Euler step on manifold)
        norm_v = np.linalg.norm(v)
        if norm_v > 1e-10:
            x_new = np.cos(norm_v) * x + np.sin(norm_v) * v / norm_v
        else:
            x_new = x
        x = x_new / np.linalg.norm(x_new)
        
        trajectory.append(x.copy())
    
    trajectory = np.array(trajectory)  # (n_steps+1, 3)
    
    # Subsample n_points from the trajectory
    indices = np.linspace(0, len(trajectory) - 1, n_points).astype(int)
    points = trajectory[indices]
    
    return torch.tensor(points, device=device, dtype=dtype)


def load_earth_dataset(name, data_dir=None, device='cpu', dtype=torch.float64):
    """
    Load an earth science dataset (earthquake, volcano, fire, flood).
    
    CSV files contain lat/lon in degrees. We convert:
      lat, lon → theta, phi → (x, y, z) on S2
    where theta = pi/2 - lat (colatitude), phi = lon (in radians).
    
    Args:
        name: 'earthquake', 'volcano', 'fire', or 'flood'
        data_dir: directory containing CSV files (default: ../riemannian-score-sde/data)
        device: torch device
        dtype: torch dtype
    Returns:
        points: (N, 3) on S2
    """
    import os
    import csv
    
    if data_dir is None:
        # Try relative to this file first, then the riemannian-score-sde data dir
        this_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(this_dir, 'data'),
            os.path.join(this_dir, '..', 'riemannian-score-sde', 'data'),
        ]
        for d in candidates:
            if os.path.isdir(d):
                data_dir = d
                break
        if data_dir is None:
            raise FileNotFoundError(
                f"Cannot find data directory. Tried: {candidates}. "
                f"Please pass data_dir explicitly."
            )
    
    file_map = {
        'earthquake': ('quakes_all.csv', 4),   # skip 4 header lines
        'volcano': ('volerup.csv', 2),          # skip 2 header lines
        'fire': ('fire.csv', 1),                # skip 1 header line
        'flood': ('flood.csv', 2),              # skip 2 header lines
    }
    
    if name not in file_map:
        raise ValueError(f"Unknown earth dataset: {name}. Choose from {list(file_map.keys())}")
    
    filename, skip_header = file_map[name]
    filepath = os.path.join(data_dir, filename)
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    # Read CSV
    lats, lons = [], []
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            if i < skip_header:
                continue
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) < 2:
                continue
            try:
                lat = float(parts[0])
                lon = float(parts[1])
                if -90 <= lat <= 90 and -180 <= lon <= 360:
                    lats.append(lat)
                    lons.append(lon)
            except ValueError:
                continue
    
    lats = np.array(lats)
    lons = np.array(lons)
    
    # Convert degrees → radians
    # Colatitude: theta = pi/2 - lat_rad (0 at north pole, pi at south)
    # Azimuth: phi = lon_rad
    lat_rad = np.deg2rad(lats)
    lon_rad = np.deg2rad(lons)
    
    theta = np.pi / 2 - lat_rad  # colatitude
    phi = lon_rad
    
    # Spherical to Cartesian
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    
    points = np.stack([x, y, z], axis=-1)
    points = torch.tensor(points, device=device, dtype=dtype)
    points = F.normalize(points, dim=-1)
    
    return points


def get_dataset(config):
    """
    Get dataset based on config.
    
    Args:
        config: ExperimentConfig
    Returns:
        points: (n_data_points, 3) on S2
    """
    device = config.get_device()
    dtype = config.get_dtype()
    
    if config.dataset == 'spiral':
        return generate_spiral(
            n_points=config.n_data_points,
            k=config.spiral_k,
            noise_std=config.spiral_noise,
            device=device, dtype=dtype
        )
    elif config.dataset == 'vmf':
        return generate_vmf_mixture(
            n_points=config.n_data_points,
            kappa=config.vmf_kappa,
            device=device, dtype=dtype
        )
    elif config.dataset == 'fbm':
        return generate_fbm_trajectory(
            n_points=config.n_data_points,
            H=config.fbm_H,
            device=device, dtype=dtype
        )
    elif config.dataset in ('earthquake', 'volcano', 'fire', 'flood'):
        data = load_earth_dataset(config.dataset, device=device, dtype=dtype)
        # If n_data_points is set and smaller than data, subsample
        if hasattr(config, 'n_data_points') and config.n_data_points < len(data):
            perm = torch.randperm(len(data))[:config.n_data_points]
            data = data[perm]
        return data
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")

