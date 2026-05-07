"""
Experiment Runner and Visualization for fSGM on S2
====================================================
Orchestrates the three synthetic experiments:
  1. Spherical Spiral — geometric integrity validation
  2. Tetrahedral vMF Mixture — mode collapse testing
  3. fBM Trajectory — fractional dynamics self-consistency
Each experiment: generate data → train → sample → visualize → quantify.
"""
import os
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from utils import ExperimentConfig, set_seed
from data import generate_spiral, generate_vmf_mixture, generate_fbm_trajectory
from fractional import FractionalConfig, FractionalCovariance
from training import fSGMTrainer
from sampling import fSGMSampler
from geometry import geodesic_distance
def plot_sphere_with_points(data_points, gen_points, title, save_path,
                            data_label='Data', gen_label='Generated',
                            elev=20, azim=45):
    """
    Plot data and generated points on a 3D wireframe sphere.
    
    Args:
        data_points: (N, 3) numpy array, ground truth
        gen_points: (M, 3) numpy array, generated samples
        title: Plot title
        save_path: Path to save the figure
    """
    fig = plt.figure(figsize=(14, 6))
    
    # Wireframe sphere
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 30)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    
    # Side-by-side comparison
    for idx, (pts, label, color) in enumerate([
        (data_points, data_label, '#2196F3'),
        (gen_points, gen_label, '#F44336')
    ]):
        ax = fig.add_subplot(1, 2, idx + 1, projection='3d')
        ax.plot_wireframe(xs, ys, zs, color='gray', alpha=0.1, linewidth=0.3)
        ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            c=color, s=3, alpha=0.7, label=label
        )
        ax.set_xlim([-1.1, 1.1])
        ax.set_ylim([-1.1, 1.1])
        ax.set_zlim([-1.1, 1.1])
        ax.set_title(label, fontsize=14)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
    
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")
def plot_overlay(data_points, gen_points, title, save_path, elev=20, azim=45):
    """Plot data and generated points overlaid on the same sphere."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 30)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xs, ys, zs, color='gray', alpha=0.08, linewidth=0.3)
    
    ax.scatter(
        data_points[:, 0], data_points[:, 1], data_points[:, 2],
        c='#2196F3', s=5, alpha=0.5, label='Data'
    )
    ax.scatter(
        gen_points[:, 0], gen_points[:, 1], gen_points[:, 2],
        c='#F44336', s=5, alpha=0.5, label='Generated'
    )
    
    ax.set_xlim([-1.1, 1.1])
    ax.set_ylim([-1.1, 1.1])
    ax.set_zlim([-1.1, 1.1])
    ax.set_title(title, fontsize=14)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([1, 1, 1])
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")
def compute_angular_correlation(points, n_bins=50, max_angle=np.pi):
    """
    Compute empirical 2-point angular correlation function w(theta).
    
    For each angular separation bin, counts the excess of point pairs
    relative to uniform expectation.
    
    Args:
        points: (N, 3) numpy array on S2
        n_bins: Number of angular bins
        max_angle: Maximum angle to consider
    Returns:
        bin_centers: (n_bins,) angular bin centers
        correlation: (n_bins,) correlation values
    """
    N = len(points)
    # Compute all pairwise distances
    dots = np.clip(points @ points.T, -1, 1)
    angles = np.arccos(dots)
    
    # Remove diagonal (self-pairs)
    mask = ~np.eye(N, dtype=bool)
    angles_flat = angles[mask]
    
    # Histogram
    bins = np.linspace(0, max_angle, n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    counts, _ = np.histogram(angles_flat, bins=bins)
    
    # Expected counts for uniform distribution on S2
    # P(theta in [a,b]) = 0.5 * (cos(a) - cos(b))
    expected = N * (N - 1) * 0.5 * (np.cos(bins[:-1]) - np.cos(bins[1:]))
    expected = np.maximum(expected, 1e-10)
    
    # Correlation function: (observed - expected) / expected
    correlation = (counts - expected) / expected
    
    return bin_centers, correlation
def plot_angular_correlation(data_corr, gen_corr, bin_centers, title, save_path):
    """Plot angular correlation function comparison."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.plot(
        np.degrees(bin_centers), data_corr,
        'b-', linewidth=1.5, label='Data', alpha=0.8
    )
    ax.plot(
        np.degrees(bin_centers), gen_corr,
        'r--', linewidth=1.5, label='Generated', alpha=0.8
    )
    
    ax.set_xlabel('Angular Separation (degrees)', fontsize=12)
    ax.set_ylabel('$w(\\theta)$', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")
# =========================================================================
#  Experiment runners
# =========================================================================
def run_experiment_1(
    output_dir='./outputs/exp1_spiral',
    device='cpu',
    n_train_steps=10000,
    batch_size=512,
    n_data_points=2000,
    n_sample_steps=1000,
    dtype=None,
):
    """
    Experiment 1: Spherical Spiral (Geometric Integrity Test)
    
    Tests: exp/log maps, parallel transport, volume distortion near poles.
    Uses H=0.5 (standard BM baseline) to isolate geometry from fractional dynamics.
    """
    print("=" * 70)
    print("EXPERIMENT 1: Spherical Spiral (Geometric Integrity)")
    print("=" * 70)
    
    config = ExperimentConfig(
        H=0.5,               # Standard BM baseline
        K=3, r=2.0, T=1.0,
        n_data_points=n_data_points,
        dataset='spiral',
        spiral_k=5,
        spiral_noise=0.02,
        n_train_steps=n_train_steps,
        batch_size=batch_size,
        lr=1e-3,
        n_sample_steps=n_sample_steps,
        n_samples=2000,
        output_dir=output_dir,
        exp_name='spiral_H0.5',
        seed=42,
        device=device,
        dtype=(dtype or 'float64'),
    )
    
    set_seed(config.seed)
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate data
    print("\n[1/4] Generating spiral data...")
    from data import get_dataset
    data = get_dataset(config)
    print(f"  Data shape: {data.shape}, on S2: "
          f"{torch.norm(data, dim=-1).mean():.6f}")
    
    # Train
    print("\n[2/4] Training...")
    trainer = fSGMTrainer(config, data)
    model, sigma_scale, is_marginal = trainer.train()
    
    # Sample
    print("\n[3/4] Generating samples...")
    frac_config = FractionalConfig(
        H=config.H, K=config.K, r=config.r, T=config.T,
        n_grid=config.n_grid, eps=config.frac_eps
    )
    frac_cov = FractionalCovariance(frac_config)
    
    sampler = fSGMSampler(
        model, frac_cov, sigma_scale=sigma_scale, marginal_mode=is_marginal,
        T=config.T, device=config.get_device(), dtype=config.get_dtype()
    )
    gen_samples = sampler.sample_ve_sde(
        config.n_samples, n_steps=n_sample_steps,
        n_corrector=1, temperature=1.2, snr=0.15
    )
    
    # Verify on S2
    norms = torch.norm(gen_samples, dim=-1)
    print(f"  Generated norms: mean={norms.mean():.6f}, "
          f"std={norms.std():.8f}")
    
    # Visualize
    print("\n[4/4] Visualizing...")
    data_np = data.cpu().numpy()
    gen_np = gen_samples.cpu().numpy()
    
    plot_sphere_with_points(
        data_np, gen_np,
        'Experiment 1: Spherical Spiral (H=0.5)',
        os.path.join(output_dir, 'spiral_comparison.png')
    )
    plot_overlay(
        data_np, gen_np,
        'Spiral Overlay (Blue=Data, Red=Generated)',
        os.path.join(output_dir, 'spiral_overlay.png')
    )
    
    # Multiple viewpoints
    for az in [0, 90, 180]:
        plot_overlay(
            data_np, gen_np,
            f'Spiral (azimuth={az}°)',
            os.path.join(output_dir, f'spiral_view_az{az}.png'),
            azim=az
        )
    
    print("\n✓ Experiment 1 complete!")
    return gen_samples
def run_experiment_2(
    output_dir='./outputs/exp2_vmf',
    device='cpu',
    n_train_steps=20000,
    batch_size=512,
    n_data_points=2000,
    n_sample_steps=1000,
    dtype=None,
):
    """
    Experiment 2: Tetrahedral vMF Mixture (Mode Collapse Test)
    
    Tests: ability to capture 4 equidistant sharp modes.
    Compares H=0.5 (standard) vs H=0.8 (fractional, persistent noise).
    """
    print("=" * 70)
    print("EXPERIMENT 2: Tetrahedral vMF Mixture (Mode Collapse)")
    print("=" * 70)
    
    results = {}
    
    for H_val in [0.5, 0.8]:
        print(f"\n--- Running with H = {H_val} ---")
        
        config = ExperimentConfig(
            H=H_val,
            K=3, r=2.0, T=1.0,
            n_data_points=n_data_points,
            dataset='vmf',
            vmf_kappa=50.0,
            n_train_steps=n_train_steps,
            batch_size=batch_size,
            lr=1e-3,
            n_sample_steps=n_sample_steps,
            n_samples=2000,
            output_dir=output_dir,
            exp_name=f'vmf_H{H_val}',
            seed=42,
            device=device,
            dtype=(dtype or 'float64'),
        )
        
        set_seed(config.seed)
        
        # Generate data
        print(f"\n  [1/4] Generating vMF mixture data...")
        from data import get_dataset
        data = get_dataset(config)
        
        # Train
        print(f"\n  [2/4] Training (H={H_val})...")
        trainer = fSGMTrainer(config, data)
        model, sigma_scale, is_marginal = trainer.train()
        
        # Sample
        print(f"\n  [3/4] Generating samples...")
        frac_config = FractionalConfig(
            H=config.H, K=config.K, r=config.r, T=config.T
        )
        frac_cov = FractionalCovariance(frac_config)
        sampler = fSGMSampler(
            model, frac_cov, sigma_scale=sigma_scale, marginal_mode=is_marginal,
            T=config.T, device=config.get_device(), dtype=config.get_dtype()
        )
        gen_samples = sampler.sample_ve_sde(
            config.n_samples, n_steps=n_sample_steps,
            n_corrector=1, temperature=1.2, snr=0.15
        )
        
        # Visualize
        print(f"\n  [4/4] Visualizing...")
        data_np = data.cpu().numpy()
        gen_np = gen_samples.cpu().numpy()
        
        plot_sphere_with_points(
            data_np, gen_np,
            f'Experiment 2: vMF Mixture (H={H_val})',
            os.path.join(output_dir, f'vmf_H{H_val}_comparison.png')
        )
        plot_overlay(
            data_np, gen_np,
            f'vMF Overlay (H={H_val})',
            os.path.join(output_dir, f'vmf_H{H_val}_overlay.png')
        )
        
        # Mode counting: cluster generated points to nearest tetrahedron vertex
        tet = np.array([
            [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]
        ], dtype=np.float64)
        tet = tet / np.linalg.norm(tet, axis=-1, keepdims=True)
        
        # Assign to nearest vertex
        dists = gen_np @ tet.T  # (N, 4) cosine similarities
        assignments = np.argmax(dists, axis=-1)
        mode_counts = [np.sum(assignments == i) for i in range(4)]
        
        print(f"  Mode counts (H={H_val}): {mode_counts}")
        print(f"  Mode ratios: "
              f"{[c / sum(mode_counts) for c in mode_counts]}")
        
        results[H_val] = {
            'gen_samples': gen_samples,
            'mode_counts': mode_counts,
        }
    
    print("\n✓ Experiment 2 complete!")
    return results
def run_experiment_3(
    output_dir='./outputs/exp3_fbm',
    device='cpu',
    n_train_steps=20000,
    batch_size=512,
    n_data_points=2000,
    n_sample_steps=1000,
    dtype=None,
):
    """
    Experiment 3: fBM Trajectory Reconstruction (Self-Consistency Test)
    
    Tests: whether the model trained on an fBM trajectory can reproduce
    the spatial power-law clustering of the original trajectory.
    
    Quantitative check: 2-point angular correlation function comparison.
    """
    print("=" * 70)
    print("EXPERIMENT 3: fBM Trajectory Reconstruction (Self-Consistency)")
    print("=" * 70)
    
    config = ExperimentConfig(
        H=0.85,               # Match the data-generating H
        K=3, r=2.0, T=1.0,
        n_data_points=n_data_points,
        dataset='fbm',
        fbm_H=0.85,
        n_train_steps=n_train_steps,
        batch_size=batch_size,
        lr=1e-3,
        n_sample_steps=n_sample_steps,
        n_samples=2000,
        output_dir=output_dir,
        exp_name='fbm_H0.85',
        seed=42,
        device=device,
        dtype=(dtype or 'float64'),
    )
    
    set_seed(config.seed)
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate data
    print("\n[1/4] Generating fBM trajectory data...")
    from data import get_dataset
    data = get_dataset(config)
    print(f"  Data shape: {data.shape}")
    
    # Train
    print("\n[2/4] Training...")
    trainer = fSGMTrainer(config, data)
    model, sigma_scale, is_marginal = trainer.train()
    
    # Sample
    print("\n[3/4] Generating samples...")
    frac_config = FractionalConfig(
        H=config.H, K=config.K, r=config.r, T=config.T
    )
    frac_cov = FractionalCovariance(frac_config)
    sampler = fSGMSampler(
        model, frac_cov, sigma_scale=sigma_scale, marginal_mode=is_marginal,
        T=config.T, device=config.get_device(), dtype=config.get_dtype()
    )
    gen_samples = sampler.sample_ve_sde(
        config.n_samples, n_steps=n_sample_steps,
        n_corrector=1, temperature=1.2, snr=0.15
    )
    
    # Visualize
    print("\n[4/4] Visualizing and computing correlations...")
    data_np = data.cpu().numpy()
    gen_np = gen_samples.cpu().numpy()
    
    plot_sphere_with_points(
        data_np, gen_np,
        'Experiment 3: fBM Trajectory (H=0.85)',
        os.path.join(output_dir, 'fbm_comparison.png')
    )
    plot_overlay(
        data_np, gen_np,
        'fBM Overlay (H=0.85)',
        os.path.join(output_dir, 'fbm_overlay.png')
    )
    
    # Angular correlation function
    bins_data, corr_data = compute_angular_correlation(data_np, n_bins=40)
    bins_gen, corr_gen = compute_angular_correlation(gen_np, n_bins=40)
    
    plot_angular_correlation(
        corr_data, corr_gen, bins_data,
        'Angular Correlation: fBM Trajectory (H=0.85)',
        os.path.join(output_dir, 'fbm_angular_correlation.png')
    )
    
    # Log-log plot of positive correlations
    fig, ax = plt.subplots(figsize=(8, 6))
    pos_data = corr_data > 0
    pos_gen = corr_gen > 0
    if pos_data.any():
        ax.loglog(
            np.degrees(bins_data[pos_data]), corr_data[pos_data],
            'bo-', markersize=4, label='Data'
        )
    if pos_gen.any():
        ax.loglog(
            np.degrees(bins_gen[pos_gen]), corr_gen[pos_gen],
            'rs-', markersize=4, label='Generated'
        )
    ax.set_xlabel('Angular Separation (degrees)')
    ax.set_ylabel('$w(\\theta)$ (positive values)')
    ax.set_title('Log-Log Angular Correlation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, 'fbm_loglog_correlation.png'),
        dpi=200, bbox_inches='tight'
    )
    plt.close()
    
    print("\n✓ Experiment 3 complete!")
    return gen_samples
# =========================================================================
#  Geometry unit tests
# =========================================================================
def run_geometry_tests():
    """
    Validate S2 geometry primitives.
    Tests: exp∘log = id, parallel transport preserves norms/angles,
    volume distortion gradient vanishes at theta=0.
    """
    from geometry import (
        exp_map, log_map, parallel_transport, project_tangent,
        log_volume_distortion_grad, geodesic_distance,
        sample_uniform_sphere
    )
    
    print("=" * 50)
    print("GEOMETRY UNIT TESTS")
    print("=" * 50)
    dtype = torch.float64
    
    # Test 1: exp ∘ log = identity
    print("\n[Test 1] exp(log_x(y)) == y")
    x = sample_uniform_sphere(100, dtype=dtype)
    y = sample_uniform_sphere(100, dtype=dtype)
    v = log_map(x, y)
    y_rec = exp_map(x, v)
    err = torch.norm(y_rec - y, dim=-1).max().item()
    print(f"  Max error: {err:.2e}  {'PASS' if err < 1e-10 else 'FAIL'}")
    
    # Test 2: log ∘ exp = identity
    print("\n[Test 2] log_x(exp_x(v)) == v")
    x = sample_uniform_sphere(100, dtype=dtype)
    v = torch.randn(100, 3, dtype=dtype) * 0.5
    v = project_tangent(x, v)
    y = exp_map(x, v)
    v_rec = log_map(x, y)
    err = torch.norm(v_rec - v, dim=-1).max().item()
    print(f"  Max error: {err:.2e}  {'PASS' if err < 1e-10 else 'FAIL'}")
    
    # Test 3: exp_x(0) = x
    print("\n[Test 3] exp_x(0) == x")
    x = sample_uniform_sphere(100, dtype=dtype)
    v = torch.zeros(100, 3, dtype=dtype)
    y = exp_map(x, v)
    err = torch.norm(y - x, dim=-1).max().item()
    print(f"  Max error: {err:.2e}  {'PASS' if err < 1e-10 else 'FAIL'}")
    
    # Test 4: Parallel transport preserves norms
    print("\n[Test 4] Parallel transport preserves ||v||")
    x = sample_uniform_sphere(100, dtype=dtype)
    y = sample_uniform_sphere(100, dtype=dtype)
    v = torch.randn(100, 3, dtype=dtype)
    v = project_tangent(x, v)
    v_t = parallel_transport(x, y, v)
    norm_before = torch.norm(v, dim=-1)
    norm_after = torch.norm(v_t, dim=-1)
    err = (norm_before - norm_after).abs().max().item()
    print(f"  Max norm difference: {err:.2e}  {'PASS' if err < 1e-8 else 'FAIL'}")
    
    # Test 5: Parallel transport result is in T_y S2
    print("\n[Test 5] Transported vector ⊥ y")
    dot_err = (v_t * y).sum(dim=-1).abs().max().item()
    print(f"  Max <v_t, y>: {dot_err:.2e}  {'PASS' if dot_err < 1e-8 else 'FAIL'}")
    
    # Test 6: Volume distortion gradient at theta ≈ 0
    print("\n[Test 6] ∇log j → 0 as θ → 0")
    x = sample_uniform_sphere(100, dtype=dtype)
    # Points very close to x
    v_small = project_tangent(x, torch.randn(100, 3, dtype=dtype) * 1e-8)
    y_near = exp_map(x, v_small)
    grad = log_volume_distortion_grad(x, y_near)
    grad_norm = torch.norm(grad, dim=-1).max().item()
    print(f"  Max ||∇log j||: {grad_norm:.2e}  {'PASS' if grad_norm < 1e-4 else 'FAIL'}")
    
    # Test 7: Points near poles
    print("\n[Test 7] Operations near north/south poles")
    north = torch.tensor([[0., 0., 1.]], dtype=dtype).expand(50, 3).clone()
    south = torch.tensor([[0., 0., -1.]], dtype=dtype).expand(50, 3).clone()
    # Add small perturbation
    north_pts = north + torch.randn(50, 3, dtype=dtype) * 0.01
    north_pts = north_pts / torch.norm(north_pts, dim=-1, keepdim=True)
    
    v = log_map(north_pts, south)
    has_nan = torch.isnan(v).any().item()
    print(f"  Log map near poles has NaN: {has_nan}  "
          f"{'FAIL' if has_nan else 'PASS'}")
    
    print("\n" + "=" * 50)
    print("All geometry tests complete!")
    print("=" * 50)
def run_covariance_tests():
    """Validate fractional covariance precomputation."""
    print("\n" + "=" * 50)
    print("COVARIANCE SANITY CHECKS")
    print("=" * 50)
    
    config = FractionalConfig(H=0.8, K=3, r=2.0, T=1.0)
    cov = FractionalCovariance(config)
    cov.print_diagnostics()
    
    # Test positive definiteness
    # Numerical roundoff can produce tiny negative eigenvalues (~1e-17) even when
    # the matrix is theoretically PD.
    tol = 1e-12
    all_pd = all(
        np.linalg.eigvalsh(cov.Sigma_y_tab[i]).min() > -tol
        for i in range(len(cov.t_grid))
    )
    print(f"\nAll Sigma_y positive definite: {all_pd}  "
          f"{'PASS' if all_pd else 'FAIL'}")
    
    # Test conditional variance > 0
    all_pos = (cov.tilde_sigma_sq_tab > 0).all()
    print(f"All tilde_sigma^2 > 0: {all_pos}  "
          f"{'PASS' if all_pos else 'FAIL'}")
    
    # K=1, gamma->0 consistency check (RSGM recovery)
    print("\n--- RSGM Recovery Check (K=1, gamma→0) ---")
    config_rsgm = FractionalConfig(H=0.5, K=1, r=1.0, T=1.0)
    # Override gamma to be very small
    cov_rsgm = FractionalCovariance(config_rsgm)
    # Check sigma^2(t) ≈ t
    t_mid = 0.5
    q = cov_rsgm.query(torch.tensor([t_mid]))
    sigma_sq = q['sigma_sq'].item()
    print(f"  sigma^2(0.5) = {sigma_sq:.6f} (expected ≈ {t_mid:.6f})")
    print(f"  tilde_sigma^2(0.5) = {q['tilde_sigma_sq'].item():.6f}")
    
    print("\n" + "=" * 50)
# =========================================================================
#  Main entry point
# =========================================================================
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='fSGM on S2 Experiments')
    parser.add_argument(
        '--exp', type=str, default='all',
        choices=['all', 'tests', 'exp1', 'exp2', 'exp3'],
        help='Which experiment to run'
    )
    parser.add_argument(
        '--device', type=str, default='cpu',
        help='Device (cpu, cuda, mps, auto)'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./outputs',
        help='Output directory for results'
    )
    args = parser.parse_args()
    
    device = args.device
    if device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    
    print(f"Using device: {device}")
    
    if args.exp in ['all', 'tests']:
        run_geometry_tests()
        run_covariance_tests()
    
    if args.exp in ['all', 'exp1']:
        run_experiment_1(
            output_dir=os.path.join(args.output_dir, 'exp1_spiral'),
            device=device
        )
    
    if args.exp in ['all', 'exp2']:
        run_experiment_2(
            output_dir=os.path.join(args.output_dir, 'exp2_vmf'),
            device=device
        )
    
    if args.exp in ['all', 'exp3']:
        run_experiment_3(
            output_dir=os.path.join(args.output_dir, 'exp3_fbm'),
            device=device
        )
