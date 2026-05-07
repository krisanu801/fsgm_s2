#!/usr/bin/env python3
"""
fSGM on S2 — Main Entry Point
================================
Run experiments with the Fractional Score-Based Generative Model on S2.

Usage:
  # Run unit tests
  python run.py --exp tests

  # Synthetic experiments
  python run.py --exp vmf --device auto
  python run.py --exp spiral --device auto
  python run.py --exp fbm --device auto

  # Earth science datasets (earthquake, volcano, fire, flood)
  python run.py --exp earthquake --device auto
  python run.py --exp fire --device auto
  python run.py --exp flood --device auto
  python run.py --exp volcano --device auto

  # Run all synthetic experiments
  python run.py --exp all --device auto
"""

import os
import sys
import argparse
import torch
import numpy as np

# Ensure matplotlib/font caches go to a writable location (common in sandboxes).
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp")

# Add this directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import ExperimentConfig, set_seed
from data import get_dataset, load_earth_dataset
from fractional import FractionalConfig, FractionalCovariance
from training import fSGMTrainer
from sampling import fSGMSampler
from experiments import (
    plot_sphere_with_points, plot_overlay,
    compute_angular_correlation, plot_angular_correlation,
    run_geometry_tests, run_covariance_tests,
)
from earth_vis import plot_earth_density, default_pdf_name, save_latlon_csv


def resolve_device(device_str):
    """Resolve device string to torch device."""
    if device_str == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    return device_str


def run_earth_experiment(dataset_name, output_dir, device, H=0.7,
                         n_train_steps=20000, n_sample_steps=1000,
                         batch_size=512, lr=1e-3, dtype_override=None):
    """
    Run fSGM on an earth science dataset.
    
    Args:
        dataset_name: 'earthquake', 'volcano', 'fire', or 'flood'
        output_dir: directory for outputs
        device: torch device string
        H: Hurst index
        n_train_steps: number of training steps
        n_sample_steps: number of sampling steps
    """
    print("=" * 70)
    print(f"EARTH EXPERIMENT: {dataset_name.upper()} (H={H})")
    print("=" * 70)
    
    exp_dir = os.path.join(output_dir, f'{dataset_name}_H{H}')
    os.makedirs(exp_dir, exist_ok=True)
    
    # Choose dtype early (affects dataset tensors, tables, model)
    if dtype_override is None:
        dtype_torch = torch.float32 if torch.device(device).type == "mps" else torch.float64
        dtype_str = "float32" if dtype_torch == torch.float32 else "float64"
    else:
        dtype_str = dtype_override
        dtype_torch = torch.float32 if dtype_override == "float32" else torch.float64

    # Load earth data
    print(f"\n[1/4] Loading {dataset_name} data...")
    # Accept baseline spelling/aliases
    dataset_key = dataset_name.lower()
    if dataset_key == "volcanoe":
        dataset_key = "volcano"
    data = load_earth_dataset(dataset_key, device=device, dtype=dtype_torch)
    n_data = len(data)
    print(f"  Loaded {n_data} points, on S2: "
          f"{torch.norm(data, dim=-1).mean():.6f}")
    
    # Config
    config = ExperimentConfig(
        H=H,
        K=3, r=2.0, T=1.0,
        n_data_points=n_data,
        dataset=dataset_name,
        n_train_steps=n_train_steps,
        batch_size=min(batch_size, n_data),
        lr=lr,
        n_sample_steps=n_sample_steps,
        n_samples=min(2000, n_data),
        output_dir=output_dir,
        exp_name=f'{dataset_name}_H{H}',
        seed=42,
        device=device,
        dtype=dtype_str,
    )
    set_seed(config.seed)
    
    # Train
    print(f"\n[2/4] Training ({n_train_steps} steps)...")
    trainer = fSGMTrainer(config, data)
    model, sigma_scale, is_marginal = trainer.train()
    
    # Sample
    print(f"\n[3/4] Generating {config.n_samples} samples...")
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
        n_corrector=1, snr=0.15
    )
    
    norms = torch.norm(gen_samples, dim=-1)
    print(f"  Generated norms: mean={norms.mean():.6f}, std={norms.std():.8f}")
    
    # Visualize
    print(f"\n[4/4] Visualizing...")
    data_np = data.cpu().numpy()
    gen_np = gen_samples.cpu().numpy()
    
    # Side-by-side
    plot_sphere_with_points(
        data_np, gen_np,
        f'{dataset_name.capitalize()} (H={H})',
        os.path.join(exp_dir, f'{dataset_name}_comparison.png')
    )
    
    # Overlay
    plot_overlay(
        data_np, gen_np,
        f'{dataset_name.capitalize()} Overlay (Blue=Data, Red=Generated)',
        os.path.join(exp_dir, f'{dataset_name}_overlay.png')
    )
    
    # Multiple viewpoints
    for az in [0, 90, 180, 270]:
        plot_sphere_with_points(
            data_np, gen_np,
            f'{dataset_name.capitalize()} (az={az}°)',
            os.path.join(exp_dir, f'{dataset_name}_az{az}.png'),
            azim=az
        )
    
    # Angular correlation
    bins_d, corr_d = compute_angular_correlation(data_np, n_bins=40)
    bins_g, corr_g = compute_angular_correlation(gen_np, n_bins=40)
    
    plot_angular_correlation(
        corr_d, corr_g, bins_d,
        f'Angular Correlation: {dataset_name.capitalize()} (H={H})',
        os.path.join(exp_dir, f'{dataset_name}_angular_corr.png')
    )

    # Baseline-style Earth density plots (no cartopy required)
    try:
        plot_earth_density(
            data_np,
            title=f"Data density: {dataset_name}",
            save_path=os.path.join(exp_dir, default_pdf_name(f"{dataset_name}_data")),
            scatter_xyz=None,
        )
        plot_earth_density(
            gen_np,
            title=f"Generated density (fSGM): {dataset_name}",
            save_path=os.path.join(exp_dir, default_pdf_name(f"{dataset_name}_fsgm")),
            scatter_xyz=None,
        )
        plot_earth_density(
            gen_np,
            title=f"Generated density + data scatter: {dataset_name}",
            save_path=os.path.join(exp_dir, default_pdf_name(f"{dataset_name}_overlay")),
            scatter_xyz=data_np,
            scatter_alpha=0.10,
        )
        save_latlon_csv(data_np, os.path.join(exp_dir, f"{dataset_name}_data_latlon.csv"))
        save_latlon_csv(gen_np, os.path.join(exp_dir, f"{dataset_name}_gen_latlon.csv"))
    except Exception as e:
        print(f"  (Skipping earth density plot export due to error: {e})")
    
    # Save generated samples
    torch.save({
        'gen_samples': gen_samples.cpu(),
        'data_samples': data.cpu(),
        'config': {
            'dataset': dataset_name, 'H': H, 'K': 3, 'r': 2.0,
            'n_train_steps': n_train_steps, 'n_sample_steps': n_sample_steps,
        },
    }, os.path.join(exp_dir, 'results.pt'))

    # Save a lightweight JSON summary for easy comparison / scripting.
    try:
        import json

        summary = {
            "dataset": dataset_name,
            "H": H,
            "K": config.K,
            "r": config.r,
            "T": config.T,
            "n_data": int(n_data),
            "n_train_steps": int(n_train_steps),
            "n_sample_steps": int(n_sample_steps),
            "n_samples": int(config.n_samples),
            "device": str(device),
            "dtype": str(config.get_dtype()).replace("torch.", ""),
            "sigma_scale": float(sigma_scale),
            "marginal_training": bool(is_marginal),
            "angular_bins_rad": bins_d.tolist(),
            "angular_corr_data": corr_d.tolist(),
            "angular_corr_gen": corr_g.tolist(),
        }
        with open(os.path.join(exp_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
    except Exception as e:
        print(f"  (Skipping summary.json due to error: {e})")
    
    print(f"\n✓ {dataset_name.capitalize()} experiment complete!")
    print(f"  Results saved to: {exp_dir}")
    return gen_samples


def run_synthetic_experiment(dataset_name, output_dir, device, H=None,
                             n_train_steps=None, batch_size=None, n_sample_steps=None, dtype_override=None, **kwargs):
    """Run a synthetic experiment (vmf, spiral, fbm)."""
    from experiments import run_experiment_1, run_experiment_2, run_experiment_3
    
    if dataset_name == 'spiral':
        return run_experiment_1(
            output_dir=os.path.join(output_dir, 'exp1_spiral'),
            device=device,
            n_train_steps=(n_train_steps or 10000),
            batch_size=(batch_size or 512),
            n_sample_steps=(n_sample_steps or 1000),
            dtype=dtype_override,
        )
    elif dataset_name == 'vmf':
        return run_experiment_2(
            output_dir=os.path.join(output_dir, 'exp2_vmf'),
            device=device,
            n_train_steps=(n_train_steps or 20000),
            batch_size=(batch_size or 512),
            n_sample_steps=(n_sample_steps or 1000),
            dtype=dtype_override,
        )
    elif dataset_name == 'fbm':
        return run_experiment_3(
            output_dir=os.path.join(output_dir, 'exp3_fbm'),
            device=device,
            n_train_steps=(n_train_steps or 20000),
            batch_size=(batch_size or 512),
            n_sample_steps=(n_sample_steps or 1000),
            dtype=dtype_override,
        )


def main():
    parser = argparse.ArgumentParser(
        description='fSGM on S2 — Fractional Score-Based Generative Model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --exp tests          # Unit tests
  python run.py --exp vmf            # vMF mixture (4 modes)
  python run.py --exp earthquake     # Earthquake data
  python run.py --exp all            # All synthetic experiments
  python run.py --exp all_earth      # All earth datasets
        """
    )
    parser.add_argument(
        '--exp', type=str, default='tests',
        choices=[
            'tests',
            'spiral', 'vmf', 'fbm', 'all',
            's2toy', 's2_toy',
            'earthquake', 'volcano', 'volcanoe', 'fire', 'flood', 'all_earth',
        ],
        help='Which experiment to run'
    )
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: cpu, cuda, mps, auto')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory')
    parser.add_argument('--H', type=float, default=None,
                        help='Hurst index (overrides default per experiment)')
    parser.add_argument('--steps', type=int, default=None,
                        help='Training steps (overrides default)')
    parser.add_argument('--sample_steps', type=int, default=1000,
                        help='Sampling steps')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--dtype', type=str, default=None,
                        choices=['float32', 'float64'],
                        help='Override dtype (float32 or float64)')
    
    args = parser.parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Output dir: {args.output_dir}")
    
    # Unit tests
    if args.exp == 'tests':
        run_geometry_tests()
        run_covariance_tests()
        return
    
    # Synthetic experiments
    synthetic = {'spiral', 'vmf', 'fbm', 'all', 's2toy', 's2_toy'}
    earth = {'earthquake', 'volcano', 'volcanoe', 'fire', 'flood', 'all_earth'}
    
    if args.exp in synthetic:
        if args.exp in {'s2toy', 's2_toy'}:
            exps = ['vmf']
        else:
            exps = ['spiral', 'vmf', 'fbm'] if args.exp == 'all' else [args.exp]
        for exp in exps:
            run_synthetic_experiment(
                exp, args.output_dir, device,
                H=args.H,
                n_train_steps=args.steps,
                batch_size=args.batch_size,
                n_sample_steps=args.sample_steps,
                dtype_override=args.dtype,
            )
    
    elif args.exp in earth:
        earth_datasets = (['earthquake', 'volcano', 'fire', 'flood']
                         if args.exp == 'all_earth' else [args.exp])
        
        for ds in earth_datasets:
            if ds == 'volcanoe':
                ds = 'volcano'
            H = args.H if args.H is not None else 0.7
            steps = args.steps if args.steps is not None else 20000
            run_earth_experiment(
                ds, args.output_dir, device,
                H=H, n_train_steps=steps,
                n_sample_steps=args.sample_steps,
                batch_size=args.batch_size,
                lr=args.lr,
                dtype_override=args.dtype,
            )


if __name__ == '__main__':
    main()
