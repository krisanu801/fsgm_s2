import torch
import pandas as pd
from data import load_earth_dataset

for name in ['fire', 'flood', 'earthquake', 'volcano']:
    data = load_earth_dataset(name)
    print(f"Dataset {name}: shape = {data.shape}, norm = {torch.norm(data, dim=-1).mean().item():.6f}")

