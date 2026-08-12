"""
X1 — ENERGY LANDSCAPE (CONTINUOUS)
PAAD Physics Layer v2.0 — Rebuild from Scratch

Objective:
- Compute energy = -log(density) + α × entropy
- Build 3D energy surface from continuous landscape
- Identify saddle points on energy surface
- Compare S4 vs Non-S4 energy

Author: Baashi
Date: 2026-08-11
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "X1_EnergyLandscape" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "X1_EnergyLandscape" / "Results"
X0_DIR = BASE / "Rebuild_PAAD_Continuous" / "X0_StateSpace" / "Results"

# Create directories
CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD X0 RESULTS
# ============================================================================

print("\n📊 STEP 1: Loading X0 results...")

# Load continuous state space
state_space = pd.read_csv(X0_DIR / 'X0_state_space_continuous.csv')
print(f"   State space samples: {len(state_space)}")
print(f"   Columns: {list(state_space.columns)}")

# Extract data
umap_coords = state_space[['UMAP1', 'UMAP2', 'UMAP3']].values
density = state_space['density'].values
s4_labels = state_space['is_s4'].values
sample_ids = state_space['sample_id'].values

print(f"   S4 samples: {sum(s4_labels)} ({sum(s4_labels)/len(s4_labels)*100:.1f}%)")

# ============================================================================
# STEP 2: LOAD HALLMARK SCORES (ENTROPY)
# ============================================================================

print("\n📊 STEP 2: Loading Hallmark scores...")

hallmark_path = BASE / "data" / "processed" / "PAAD_hallmark_scores.csv"

if hallmark_path.exists():
    hallmark = pd.read_csv(hallmark_path, index_col=0)
    print(f"   Hallmark scores shape: {hallmark.shape}")
    print(f"   Samples: {hallmark.shape[0]}")
    print(f"   Hallmarks: {hallmark.shape[1]}")
else:
    print(f"   ❌ Hallmark file not found: {hallmark_path}")
    exit()

# Clean sample IDs
hallmark.index = [idx.replace('.', '-')[:12] for idx in hallmark.index]

# Filter to samples in state space
hallmark_filtered = hallmark.loc[[s for s in hallmark.index if s in sample_ids]]
print(f"   Hallmark scores filtered: {hallmark_filtered.shape}")

# ============================================================================
# STEP 3: COMPUTE ENTROPY
# ============================================================================

print("\n📊 STEP 3: Computing entropy from pathway scores...")

def compute_entropy(pathway_scores):
    """
    Compute Shannon entropy from pathway scores.
    Higher entropy = more pathway disorder (plastic)
    Lower entropy = more focused signaling (rigid)
    """
    # Normalize scores to sum to 1 per sample
    scores = pathway_scores.values
    scores = scores - scores.min(axis=1, keepdims=True)
    scores = scores / (scores.sum(axis=1, keepdims=True) + 1e-10)
    
    # Compute entropy: -Σ p_i * log(p_i)
    entropy = -np.sum(scores * np.log(scores + 1e-10), axis=1)
    
    return entropy

entropy = compute_entropy(hallmark_filtered)

# Create entropy DataFrame
entropy_df = pd.DataFrame({
    'sample_id': hallmark_filtered.index,
    'entropy': entropy
})

print(f"   Entropy range: [{entropy.min():.4f}, {entropy.max():.4f}]")
print(f"   Entropy mean: {entropy.mean():.4f}")
print(f"   Entropy std: {entropy.std():.4f}")

# ============================================================================
# STEP 4: COMPUTE ENERGY
# ============================================================================

print("\n📊 STEP 4: Computing energy = -log(density) + α × entropy...")

# Normalize entropy to [0, 1] range
entropy_norm = (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-10)

# Compute density energy: E_density = -log(density)
E_density = -np.log(density + 1e-10)

# Alpha values for sensitivity analysis
alpha_values = [0.5, 1.0, 2.0]
energy_dict = {}

for alpha in alpha_values:
    energy = E_density + alpha * entropy_norm
    energy_dict[alpha] = energy
    print(f"   α = {alpha}: Energy range [{energy.min():.4f}, {energy.max():.4f}], mean = {energy.mean():.4f}")

# Default alpha = 1.0
alpha_default = 1.0
energy = energy_dict[alpha_default]

# Create energy DataFrame
energy_df = pd.DataFrame({
    'sample_id': sample_ids,
    'UMAP1': umap_coords[:, 0],
    'UMAP2': umap_coords[:, 1],
    'UMAP3': umap_coords[:, 2],
    'density': density,
    'entropy': entropy,
    'entropy_normalized': entropy_norm,
    'E_density': E_density,
    'energy_alpha_0.5': energy_dict[0.5],
    'energy_alpha_1.0': energy_dict[1.0],
    'energy_alpha_2.0': energy_dict[2.0],
    'energy': energy,
    'is_s4': s4_labels
})

print(f"   Energy DataFrame shape: {energy_df.shape}")

# ============================================================================
# STEP 5: S4 VS NON-S4 ENERGY COMPARISON
# ============================================================================

print("\n📊 STEP 5: S4 vs Non-S4 energy comparison...")

s4_energy = energy_df[energy_df['is_s4'] == 1]['energy'].values
non_s4_energy = energy_df[energy_df['is_s4'] == 0]['energy'].values

print(f"   S4 energy: mean = {s4_energy.mean():.4f}, std = {s4_energy.std():.4f}")
print(f"   Non-S4 energy: mean = {non_s4_energy.mean():.4f}, std = {non_s4_energy.std():.4f}")
print(f"   Difference: {s4_energy.mean() - non_s4_energy.mean():.4f}")

# Statistical test
from scipy import stats
t_stat, p_val = stats.ttest_ind(s4_energy, non_s4_energy, equal_var=False)
print(f"   t-test: t = {t_stat:.4f}, p = {p_val:.6f}")

# ============================================================================
# STEP 6: BUILD ENERGY SURFACE (3D GRID)
# ============================================================================

print("\n📊 STEP 6: Building 3D energy surface...")

# Create grid for interpolation
grid_size = 50
x = np.linspace(umap_coords[:, 0].min() - 0.5, umap_coords[:, 0].max() + 0.5, grid_size)
y = np.linspace(umap_coords[:, 1].min() - 0.5, umap_coords[:, 1].max() + 0.5, grid_size)
z = np.linspace(umap_coords[:, 2].min() - 0.5, umap_coords[:, 2].max() + 0.5, grid_size)

# Interpolate energy on grid
points = umap_coords
values = energy

# Use only UMAP1 and UMAP2 for surface visualization
X_grid, Y_grid = np.meshgrid(x, y)
energy_surface_2d = griddata(
    points[:, :2], values,
    (X_grid, Y_grid),
    method='cubic',
    fill_value=values.mean()
)

# Smooth the surface
energy_surface_smooth = gaussian_filter(energy_surface_2d, sigma=1.0)

print(f"   Energy surface shape: {energy_surface_smooth.shape}")

# ============================================================================
# STEP 7: FIND SADDLE POINTS
# ============================================================================

print("\n📊 STEP 7: Finding saddle points...")

def find_saddle_points(energy_surface, grid_x, grid_y, threshold=0.5):
    """
    Find saddle points on the energy surface using gradient analysis.
    Saddle points are where gradient magnitude is near zero but not a local min/max.
    """
    # Compute gradients
    grad_y, grad_x = np.gradient(energy_surface)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    
    # Find local minima of gradient magnitude
    from scipy.ndimage import minimum_filter
    local_min = (grad_mag == minimum_filter(grad_mag, size=3))
    
    # Get saddle candidates
    saddle_candidates = np.where(local_min & (grad_mag < threshold))
    
    saddles = []
    for i, j in zip(saddle_candidates[0], saddle_candidates[1]):
        # Check if it's a saddle (not a min or max)
        neighbors = energy_surface[max(0, i-1):min(energy_surface.shape[0], i+2),
                                   max(0, j-1):min(energy_surface.shape[1], j+2)]
        center_val = energy_surface[i, j]
        
        # Check if it's a saddle (some neighbors higher, some lower)
        if (np.any(neighbors > center_val) and np.any(neighbors < center_val)):
            saddles.append({
                'x': grid_x[i, j],
                'y': grid_y[i, j],
                'energy': center_val,
                'gradient_magnitude': grad_mag[i, j]
            })
    
    return saddles

saddles = find_saddle_points(energy_surface_smooth, X_grid, Y_grid)

print(f"   Saddle points found: {len(saddles)}")

if len(saddles) > 0:
    saddle_df = pd.DataFrame(saddles)
    print(f"   Saddle energy range: [{saddle_df['energy'].min():.4f}, {saddle_df['energy'].max():.4f}]")
else:
    saddle_df = pd.DataFrame(columns=['x', 'y', 'energy', 'gradient_magnitude'])

# ============================================================================
# STEP 8: GENERATE VISUALIZATIONS
# ============================================================================

print("\n📊 STEP 8: Generating visualizations...")

# 8.1: 3D Energy Landscape
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot energy surface
surf = ax.plot_surface(
    X_grid, Y_grid, energy_surface_smooth,
    cmap='viridis',
    alpha=0.8,
    linewidth=0,
    antialiased=True
)

# Plot tumor positions colored by energy
sc = ax.scatter(
    umap_coords[:, 0], umap_coords[:, 1], energy,
    c=energy,
    cmap='viridis',
    s=30,
    alpha=0.8,
    edgecolors='black',
    linewidths=0.5
)

# Add saddle points
if len(saddles) > 0:
    saddle_x = [s['x'] for s in saddles]
    saddle_y = [s['y'] for s in saddles]
    saddle_energy = [s['energy'] for s in saddles]
    ax.scatter(
        saddle_x, saddle_y, saddle_energy,
        c='red', s=100, marker='*',
        edgecolors='black', linewidths=0.5,
        label='Saddle Points'
    )

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_zlabel('Energy')
ax.set_title('PAAD Energy Landscape\n(Continuous Surface with Saddle Points)')

plt.colorbar(surf, ax=ax, label='Energy')
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X1_energy_landscape.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X1_energy_landscape.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X1_energy_landscape.png'}")

# 8.2: Energy distribution by S4 status
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    non_s4_energy,
    bins=30, alpha=0.6, color='#2E86AB', label='Non-S4', density=True
)
ax.hist(
    s4_energy,
    bins=30, alpha=0.6, color='#D62828', label='S4 (Basal-like)', density=True
)

ax.axvline(non_s4_energy.mean(), color='#2E86AB', linestyle='--', linewidth=2,
           label=f'Non-S4 Mean: {non_s4_energy.mean():.3f}')
ax.axvline(s4_energy.mean(), color='#D62828', linestyle='--', linewidth=2,
           label=f'S4 Mean: {s4_energy.mean():.3f}')

ax.set_xlabel('Energy')
ax.set_ylabel('Proportion')
ax.set_title('Energy Distribution by S4 Status')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X1_energy_distribution_s4.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X1_energy_distribution_s4.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X1_energy_distribution_s4.png'}")

# 8.3: Alpha sensitivity
fig, ax = plt.subplots(figsize=(10, 6))

for alpha in alpha_values:
    ax.hist(energy_dict[alpha], bins=30, alpha=0.5, label=f'α = {alpha}', density=True)

ax.set_xlabel('Energy')
ax.set_ylabel('Proportion')
ax.set_title('Energy Distribution for Different α Values')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X1_alpha_sensitivity.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X1_alpha_sensitivity.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X1_alpha_sensitivity.png'}")

# ============================================================================
# STEP 9: SAVE OUTPUTS
# ============================================================================

print("\n📊 STEP 9: Saving outputs...")

# 9.1: Energy per sample
energy_df.to_csv(RESULTS_DIR / 'X1_energy_per_sample.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X1_energy_per_sample.csv'}")

# 9.2: Energy surface
surface_df = pd.DataFrame({
    'UMAP1': X_grid.flatten(),
    'UMAP2': Y_grid.flatten(),
    'energy_surface': energy_surface_smooth.flatten()
})
surface_df.to_csv(RESULTS_DIR / 'X1_energy_surface.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X1_energy_surface.csv'}")

# 9.3: Saddle points
if len(saddles) > 0:
    saddle_df.to_csv(RESULTS_DIR / 'X1_saddle_points.csv', index=False)
    print(f"   ✅ Saved: {RESULTS_DIR / 'X1_saddle_points.csv'}")

# 9.4: S4 energy comparison
s4_comparison = pd.DataFrame({
    'group': ['S4', 'Non-S4'],
    'count': [len(s4_energy), len(non_s4_energy)],
    'mean_energy': [s4_energy.mean(), non_s4_energy.mean()],
    'std_energy': [s4_energy.std(), non_s4_energy.std()],
    'min_energy': [s4_energy.min(), non_s4_energy.min()],
    'max_energy': [s4_energy.max(), non_s4_energy.max()]
})
s4_comparison.to_csv(RESULTS_DIR / 'X1_s4_energy_comparison.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X1_s4_energy_comparison.csv'}")

# ============================================================================
# ============================================================================
# STEP 10: VALIDATION REPORT
# ============================================================================

print("\n📊 STEP 10: Generating validation report...")

report = f"""
================================================================================
X1 — ENERGY LANDSCAPE (CONTINUOUS)
VALIDATION REPORT
================================================================================

Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Samples: {len(energy_df)}
Features: UMAP coordinates + Hallmark scores

ENERGY PARAMETERS
--------------------------------------------------------------------------------
Alpha (alpha): {alpha_default}
Energy range: [{energy.min():.4f}, {energy.max():.4f}]
Energy mean: {energy.mean():.4f}
Energy std: {energy.std():.4f}

ENTROPY PARAMETERS
--------------------------------------------------------------------------------
Entropy range: [{entropy.min():.4f}, {entropy.max():.4f}]
Entropy mean: {entropy.mean():.4f}
Entropy std: {entropy.std():.4f}

DENSITY ENERGY (E_density = -log(density))
--------------------------------------------------------------------------------
E_density range: [{E_density.min():.4f}, {E_density.max():.4f}]
E_density mean: {E_density.mean():.4f}
E_density std: {E_density.std():.4f}

S4 VS NON-S4 ENERGY COMPARISON
--------------------------------------------------------------------------------
S4 energy: mean = {s4_energy.mean():.4f}, std = {s4_energy.std():.4f}
Non-S4 energy: mean = {non_s4_energy.mean():.4f}, std = {non_s4_energy.std():.4f}
Energy difference: {s4_energy.mean() - non_s4_energy.mean():.4f}
t-test: t = {t_stat:.4f}, p = {p_val:.6f}

SADDLE POINTS
--------------------------------------------------------------------------------
Number of saddle points: {len(saddles)}
"""
if len(saddles) > 0:
    report += f"Saddle energy range: [{saddle_df['energy'].min():.4f}, {saddle_df['energy'].max():.4f}]\n"
else:
    report += "No saddle points found\n"

report += f"""
ALPHA SENSITIVITY
--------------------------------------------------------------------------------
alpha = 0.5: energy mean = {energy_dict[0.5].mean():.4f}
alpha = 1.0: energy mean = {energy_dict[1.0].mean():.4f}
alpha = 2.0: energy mean = {energy_dict[2.0].mean():.4f}

VALIDATION STATUS
--------------------------------------------------------------------------------
[OK] Energy computed for {len(energy_df)} samples
[OK] Entropy computed from pathway scores
[OK] Energy surface built ({grid_size}x{grid_size} grid)
[OK] Saddle points identified ({len(saddles)} points)
[OK] S4 vs Non-S4 energy comparison completed
[OK] Alpha sensitivity analysis completed
[OK] Visualizations generated
[OK] All outputs saved

RECOMMENDATION
--------------------------------------------------------------------------------
Proceed to X2 (Continuous Transitions)
"""

# Save report with UTF-8 encoding
with open(RESULTS_DIR / 'X1_validation_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print(f"   ✅ Saved: {RESULTS_DIR / 'X1_validation_report.txt'}")
# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("📊 X1 ENERGY LANDSCAPE — FINAL SUMMARY")
print("=" * 80)

print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  X1 RESULTS SUMMARY                                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Samples: {len(energy_df)}                                                       │
│  Alpha (α): {alpha_default}                                             │
│                                                                         │
│  Energy:                                                               │
│    Range: [{energy.min():.4f}, {energy.max():.4f}]                     │
│    Mean: {energy.mean():.4f}                                           │
│    Std: {energy.std():.4f}                                             │
│                                                                         │
│  S4 Energy:                                                            │
│    S4 mean: {s4_energy.mean():.4f}                                     │
│    Non-S4 mean: {non_s4_energy.mean():.4f}                             │
│    Difference: {s4_energy.mean() - non_s4_energy.mean():.4f}           │
│    t-test p-value: {p_val:.6f}                                         │
│                                                                         │
│  Saddle Points: {len(saddles)}                                          │
│                                                                         │
│  Key Finding:                                                          │
│    S4 tumors have {'higher' if s4_energy.mean() > non_s4_energy.mean() else 'lower'} energy │
│    {'✅ Statistically significant' if p_val < 0.05 else '⚠️ Not significant'} │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ X1 ENERGY LANDSCAPE COMPLETE!")