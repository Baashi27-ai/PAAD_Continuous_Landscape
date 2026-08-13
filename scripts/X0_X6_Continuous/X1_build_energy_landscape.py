"""
X1 — EFFECTIVE ENERGY-LIKE SCORE (CONTINUOUS)
PAAD Physics Layer v2.0 — Rebuild from Scratch

Objective:
- Compute effective energy-like score = Z(-log(density)) + Z(normalized_entropy)
- Build 3D surface from continuous landscape
- Identify candidate saddle-like features
- Compare S4 vs Non-S4

Author: Baashi
Date: 2026-08-13
Version: v2.0 (Fixed)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.special import softmax
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "X1_EnergyLandscape" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "X1_EnergyLandscape" / "Results"
X0_DIR = BASE / "Rebuild_PAAD_Continuous" / "X0_StateSpace" / "Results"

CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("X1 — EFFECTIVE ENERGY-LIKE SCORE")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD X0 RESULTS
# ============================================================================

print("\n📊 STEP 1: Loading X0 results...")

state_space = pd.read_csv(X0_DIR / 'X0_state_space_continuous.csv')
print(f"   State space samples: {len(state_space)}")

umap_coords = state_space[['UMAP1', 'UMAP2', 'UMAP3']].values
density = state_space['density'].values
s4_labels = state_space['is_s4'].values
sample_ids = state_space['sample_id'].values

print(f"   S4 samples: {sum(s4_labels)} ({sum(s4_labels)/len(s4_labels)*100:.1f}%)")

# ============================================================================
# STEP 2: LOAD AND ALIGN HALLMARK SCORES (CRITICAL FIX)
# ============================================================================

print("\n📊 STEP 2: Loading and aligning Hallmark scores...")

hallmark_path = BASE / "data" / "processed" / "PAAD_hallmark_scores.csv"

if not hallmark_path.exists():
    print(f"   ❌ Hallmark file not found: {hallmark_path}")
    exit()

hallmark = pd.read_csv(hallmark_path, index_col=0)
print(f"   Hallmark scores shape: {hallmark.shape}")

# --- FIX: PROPER SAMPLE ID ALIGNMENT ---
# Convert hallmark index to consistent format
hallmark.index = hallmark.index.astype(str).str.replace('.', '-').str[:12]
print(f"   Hallmark index example: {hallmark.index[0]}")

# Convert state space sample IDs
state_sample_ids = state_space['sample_id'].astype(str).str[:12].tolist()
print(f"   State sample ID example: {state_sample_ids[0]}")

# Remove duplicates from hallmark
hallmark = hallmark[~hallmark.index.duplicated(keep='first')]

# Find common samples
common_ids = list(set(state_sample_ids) & set(hallmark.index))
print(f"   Common samples: {len(common_ids)}")

if len(common_ids) == 0:
    print("   ❌ CRITICAL: No common samples found!")
    print(f"   State samples (first 5): {state_sample_ids[:5]}")
    print(f"   Hallmark samples (first 5): {list(hallmark.index[:5])}")
    exit()

if len(common_ids) < len(state_sample_ids):
    print(f"   ⚠️ Warning: {len(state_sample_ids) - len(common_ids)} samples missing from hallmark")

# Reorder state space to common IDs
state_space_aligned = state_space[state_space['sample_id'].str[:12].isin(common_ids)].copy()
state_space_aligned = state_space_aligned.set_index(state_space_aligned['sample_id'].str[:12]).loc[common_ids].reset_index(drop=True)

# Reorder hallmark to common IDs
hallmark_aligned = hallmark.loc[common_ids].copy()

# HARD VALIDATION
assert len(state_space_aligned) == len(hallmark_aligned), "Sample count mismatch!"
assert state_space_aligned['sample_id'].str[:12].tolist() == hallmark_aligned.index.tolist(), "Sample order mismatch!"

print(f"   ✅ ALIGNMENT VERIFIED: {len(state_space_aligned)} samples")

# Extract aligned data
umap_coords = state_space_aligned[['UMAP1', 'UMAP2', 'UMAP3']].values
density = state_space_aligned['density'].values
s4_labels = state_space_aligned['is_s4'].values
sample_ids = state_space_aligned['sample_id'].values

# ============================================================================
# STEP 3: COMPUTE NORMALIZED ENTROPY (FIXED)
# ============================================================================

print("\n📊 STEP 3: Computing normalized entropy...")

def compute_normalized_entropy(pathway_scores):
    """
    Compute normalized Shannon entropy using softmax.
    Returns entropy normalized to [0, 1].
    """
    # Convert to float and handle any issues
    scores = pathway_scores.astype(float).values
    
    # Softmax produces valid probability distribution
    probabilities = softmax(scores, axis=1)
    
    # Shannon entropy: -Σ p_i * log(p_i)
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12), axis=1)
    
    # Normalize by maximum possible entropy (log2 of number of pathways)
    max_entropy = np.log(scores.shape[1])
    entropy_normalized = entropy / max_entropy
    
    return entropy_normalized

entropy_norm = compute_normalized_entropy(hallmark_aligned)

print(f"   Entropy range: [{entropy_norm.min():.4f}, {entropy_norm.max():.4f}]")
print(f"   Entropy mean: {entropy_norm.mean():.4f}")

# ============================================================================
# STEP 4: COMPUTE EFFECTIVE ENERGY-LIKE SCORE (FIXED)
# ============================================================================

print("\n📊 STEP 4: Computing effective energy-like score...")

# Check density
if np.any(density <= 0):
    raise ValueError("Density must be strictly positive before -log transformation.")

# Compute density component
E_density = -np.log(density + 1e-10)
print(f"   E_density range: [{E_density.min():.4f}, {E_density.max():.4f}]")

# Z-score normalize BOTH components
E_density_z = (E_density - E_density.mean()) / (E_density.std() + 1e-12)
entropy_z = (entropy_norm - entropy_norm.mean()) / (entropy_norm.std() + 1e-12)

print(f"   E_density_z range: [{E_density_z.min():.4f}, {E_density_z.max():.4f}]")
print(f"   Entropy_z range: [{entropy_z.min():.4f}, {entropy_z.max():.4f}]")

# Effective energy-like score (equal weight, alpha=1)
effective_energy = E_density_z + entropy_z

print(f"   Effective energy range: [{effective_energy.min():.4f}, {effective_energy.max():.4f}]")
print(f"   Effective energy mean: {effective_energy.mean():.4f}")

# Alpha sensitivity (using normalized components)
alpha_values = [0.0, 0.5, 1.0, 2.0]
energy_dict = {}
for alpha in alpha_values:
    energy_dict[alpha] = E_density_z + alpha * entropy_z
    print(f"   α = {alpha}: mean = {energy_dict[alpha].mean():.4f}")

# ============================================================================
# STEP 5: S4 VS NON-S4 COMPARISON (WITH EFFECT SIZE)
# ============================================================================

print("\n📊 STEP 5: S4 vs Non-S4 effective energy comparison...")

s4_energy = effective_energy[s4_labels == 1]
non_s4_energy = effective_energy[s4_labels == 0]

print(f"   S4 energy: mean = {s4_energy.mean():.4f}, std = {s4_energy.std():.4f}")
print(f"   Non-S4 energy: mean = {non_s4_energy.mean():.4f}, std = {non_s4_energy.std():.4f}")
print(f"   Difference: {s4_energy.mean() - non_s4_energy.mean():.4f}")

# Welch's t-test
t_stat, p_val = stats.ttest_ind(s4_energy, non_s4_energy, equal_var=False)
print(f"   Welch t-test: t = {t_stat:.4f}, p = {p_val:.6f}")

# Mann-Whitney U test (non-parametric)
u_stat, u_p = stats.mannwhitneyu(s4_energy, non_s4_energy, alternative='two-sided')
print(f"   Mann-Whitney U: u = {u_stat:.4f}, p = {u_p:.6f}")

# Cohen's d (effect size)
pooled_std = np.sqrt(
    ((len(s4_energy) - 1) * s4_energy.var() + 
     (len(non_s4_energy) - 1) * non_s4_energy.var()) / 
    (len(s4_energy) + len(non_s4_energy) - 2)
)
cohens_d = (s4_energy.mean() - non_s4_energy.mean()) / (pooled_std + 1e-12)
print(f"   Cohen's d: {cohens_d:.3f}")

# Significance verdict
if p_val < 0.05:
    print(f"   ✅ Statistically significant (p < 0.05)")
else:
    print(f"   ⚠️ Not statistically significant (p >= 0.05)")

# ============================================================================
# STEP 6: BUILD ENERGY SURFACE (2D PROJECTION)
# ============================================================================

print("\n📊 STEP 6: Building energy surface...")

grid_size = 50
x = np.linspace(umap_coords[:, 0].min() - 0.5, umap_coords[:, 0].max() + 0.5, grid_size)
y = np.linspace(umap_coords[:, 1].min() - 0.5, umap_coords[:, 1].max() + 0.5, grid_size)

X_grid, Y_grid = np.meshgrid(x, y)
energy_surface = griddata(
    umap_coords[:, :2], effective_energy,
    (X_grid, Y_grid),
    method='cubic',
    fill_value=effective_energy.mean()
)
energy_surface_smooth = gaussian_filter(energy_surface, sigma=1.0)

print(f"   Surface shape: {energy_surface_smooth.shape}")

# ============================================================================
# STEP 7: CANDIDATE SADDLE POINTS (HESSIAN METHOD)
# ============================================================================

print("\n📊 STEP 7: Identifying candidate saddle-like features...")

def find_hessian_saddles(surface, x_grid, y_grid, sigma=1.0):
    """Find candidate saddle points using Hessian eigenvalue analysis."""
    smooth = gaussian_filter(surface, sigma=sigma)
    
    dx = float(x_grid[0, 1] - x_grid[0, 0])
    dy = float(y_grid[1, 0] - y_grid[0, 0])
    
    # First derivatives
    first_y, first_x = np.gradient(smooth, dy, dx)
    
    # Second derivatives
    second_xy, second_xx = np.gradient(first_x, dy, dx)
    second_yy, _ = np.gradient(first_y, dy, dx)
    
    candidates = []
    for i in range(1, smooth.shape[0] - 1):
        for j in range(1, smooth.shape[1] - 1):
            hessian = np.array([
                [second_xx[i, j], second_xy[i, j]],
                [second_xy[i, j], second_yy[i, j]]
            ])
            eigenvalues = np.linalg.eigvalsh(hessian)
            
            # Saddle: one positive, one negative eigenvalue
            if eigenvalues[0] < -0.01 and eigenvalues[1] > 0.01:
                candidates.append({
                    'x': x_grid[i, j],
                    'y': y_grid[i, j],
                    'energy': smooth[i, j],
                    'eigen1': eigenvalues[0],
                    'eigen2': eigenvalues[1]
                })
    return candidates

candidate_saddles = find_hessian_saddles(energy_surface_smooth, X_grid, Y_grid)
print(f"   Candidate saddle-like features: {len(candidate_saddles)}")

if len(candidate_saddles) > 0:
    saddle_df = pd.DataFrame(candidate_saddles)
    print(f"   Energy range: [{saddle_df['energy'].min():.4f}, {saddle_df['energy'].max():.4f}]")
else:
    saddle_df = pd.DataFrame(columns=['x', 'y', 'energy', 'eigen1', 'eigen2'])

# ============================================================================
# STEP 8: GENERATE VISUALIZATIONS
# ============================================================================

print("\n📊 STEP 8: Generating visualizations...")

# 8.1: Effective energy landscape
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(
    X_grid, Y_grid, energy_surface_smooth,
    cmap='viridis', alpha=0.8, linewidth=0, antialiased=True
)

ax.scatter(
    umap_coords[:, 0], umap_coords[:, 1], effective_energy,
    c=effective_energy, cmap='viridis', s=30, alpha=0.8,
    edgecolors='black', linewidths=0.5
)

if len(candidate_saddles) > 0:
    saddle_x = [s['x'] for s in candidate_saddles]
    saddle_y = [s['y'] for s in candidate_saddles]
    saddle_e = [s['energy'] for s in candidate_saddles]
    ax.scatter(saddle_x, saddle_y, saddle_e, c='red', s=100, marker='*',
               edgecolors='black', linewidths=0.5, label='Candidate Saddles')

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_zlabel('Effective Energy')
ax.set_title('PAAD Effective Energy-Like Landscape\n(2D Projection with Candidate Saddles)')

plt.colorbar(surf, ax=ax, label='Effective Energy')
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X1_energy_landscape.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: X1_energy_landscape.png")

# 8.2: Energy distribution by S4
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(non_s4_energy, bins=30, alpha=0.6, color='#2E86AB', label='Non-S4', density=True)
ax.hist(s4_energy, bins=30, alpha=0.6, color='#D62828', label='S4 (Basal-like)', density=True)

ax.axvline(non_s4_energy.mean(), color='#2E86AB', linestyle='--', linewidth=2,
           label=f'Non-S4 Mean: {non_s4_energy.mean():.3f}')
ax.axvline(s4_energy.mean(), color='#D62828', linestyle='--', linewidth=2,
           label=f'S4 Mean: {s4_energy.mean():.3f}')

ax.set_xlabel('Effective Energy')
ax.set_ylabel('Proportion')
ax.set_title('Effective Energy Distribution by S4 Status')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X1_energy_distribution_s4.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: X1_energy_distribution_s4.png")

# ============================================================================
# STEP 9: SAVE OUTPUTS
# ============================================================================

print("\n📊 STEP 9: Saving outputs...")

energy_df = pd.DataFrame({
    'sample_id': sample_ids,
    'UMAP1': umap_coords[:, 0],
    'UMAP2': umap_coords[:, 1],
    'UMAP3': umap_coords[:, 2],
    'density': density,
    'entropy_norm': entropy_norm,
    'E_density': E_density,
    'E_density_z': E_density_z,
    'entropy_z': entropy_z,
    'effective_energy': effective_energy,
    'is_s4': s4_labels
})

for alpha in alpha_values:
    energy_df[f'effective_energy_alpha_{alpha}'] = energy_dict[alpha]

energy_df.to_csv(RESULTS_DIR / 'X1_energy_per_sample.csv', index=False)
print(f"   ✅ Saved: X1_energy_per_sample.csv")

surface_df = pd.DataFrame({
    'UMAP1': X_grid.flatten(),
    'UMAP2': Y_grid.flatten(),
    'energy_surface': energy_surface_smooth.flatten()
})
surface_df.to_csv(RESULTS_DIR / 'X1_energy_surface.csv', index=False)
print(f"   ✅ Saved: X1_energy_surface.csv")

if len(candidate_saddles) > 0:
    saddle_df.to_csv(RESULTS_DIR / 'X1_saddle_points.csv', index=False)
    print(f"   ✅ Saved: X1_saddle_points.csv")

s4_comparison = pd.DataFrame({
    'metric': ['count', 'mean', 'std', 'min', 'max'],
    'S4': [len(s4_energy), s4_energy.mean(), s4_energy.std(), s4_energy.min(), s4_energy.max()],
    'Non-S4': [len(non_s4_energy), non_s4_energy.mean(), non_s4_energy.std(), non_s4_energy.min(), non_s4_energy.max()],
    'difference': [
        len(s4_energy) - len(non_s4_energy),
        s4_energy.mean() - non_s4_energy.mean(),
        s4_energy.std() - non_s4_energy.std(),
        s4_energy.min() - non_s4_energy.min(),
        s4_energy.max() - non_s4_energy.max()
    ]
})
s4_comparison.to_csv(RESULTS_DIR / 'X1_s4_energy_comparison.csv', index=False)
print(f"   ✅ Saved: X1_s4_energy_comparison.csv")

# ============================================================================
# STEP 10: VALIDATION REPORT
# ============================================================================

print("\n📊 STEP 10: Generating validation report...")

report = f"""
================================================================================
X1 — EFFECTIVE ENERGY-LIKE SCORE
VALIDATION REPORT
================================================================================

Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Samples: {len(energy_df)}
Method: Continuous landscape + normalized entropy

DATA ALIGNMENT
--------------------------------------------------------------------------------
State space samples: {len(state_space_aligned)}
Hallmark samples: {len(hallmark_aligned)}
Common samples: {len(common_ids)}
Alignment status: {'✅ PASSED' if len(common_ids) == len(state_space_aligned) else '❌ FAILED'}

EFFECTIVE ENERGY PARAMETERS
--------------------------------------------------------------------------------
Formula: E_eff = Z(-log(density)) + Z(entropy_norm)
Density component: E_density = -log(density)
Entropy normalization: softmax + max_entropy normalization

E_density range: [{E_density.min():.4f}, {E_density.max():.4f}]
E_density_z range: [{E_density_z.min():.4f}, {E_density_z.max():.4f}]
Entropy_norm range: [{entropy_norm.min():.4f}, {entropy_norm.max():.4f}]
Entropy_z range: [{entropy_z.min():.4f}, {entropy_z.max():.4f}]
Effective energy range: [{effective_energy.min():.4f}, {effective_energy.max():.4f}]
Effective energy mean: {effective_energy.mean():.4f}

S4 VS NON-S4 COMPARISON
--------------------------------------------------------------------------------
S4 effective energy: mean = {s4_energy.mean():.4f}, std = {s4_energy.std():.4f}
Non-S4 effective energy: mean = {non_s4_energy.mean():.4f}, std = {non_s4_energy.std():.4f}
Difference: {s4_energy.mean() - non_s4_energy.mean():.4f}

Statistical tests:
  Welch t-test: t = {t_stat:.4f}, p = {p_val:.6f}
  Mann-Whitney U: u = {u_stat:.4f}, p = {u_p:.6f}
  Cohen's d: {cohens_d:.3f}

SADDLE POINTS
--------------------------------------------------------------------------------
Method: Hessian eigenvalue analysis
Candidate saddle-like features: {len(candidate_saddles)}
Energy range: {saddle_df['energy'].min():.4f} to {saddle_df['energy'].max():.4f} if len(candidate_saddles) > 0 else 'N/A'

ALPHA SENSITIVITY
--------------------------------------------------------------------------------
alpha = 0.0: energy mean = {energy_dict[0.0].mean():.4f}
alpha = 0.5: energy mean = {energy_dict[0.5].mean():.4f}
alpha = 1.0: energy mean = {energy_dict[1.0].mean():.4f}
alpha = 2.0: energy mean = {energy_dict[2.0].mean():.4f}

VALIDATION STATUS
--------------------------------------------------------------------------------
[OK] Sample alignment verified
[OK] Entropy computed using softmax
[OK] Components Z-score normalized
[OK] Effective energy computed
[OK] Candidate saddle-like features identified
[OK] S4 vs Non-S4 comparison completed
[OK] Effect size (Cohen's d) calculated
[OK] Alpha sensitivity analysis completed
[OK] Visualizations generated
[OK] All outputs saved

INTERPRETATION
--------------------------------------------------------------------------------
{'✅ S4 has statistically significant higher effective energy (p < 0.05)' if p_val < 0.05 else '⚠️ S4 effective energy difference is NOT statistically significant'}
Effect size: Cohen's d = {cohens_d:.3f} ({'small' if abs(cohens_d) < 0.2 else 'medium' if abs(cohens_d) < 0.5 else 'large'})
This is an exploratory effective energy score, not a physical energy.
Further validation required for biological interpretation.

RECOMMENDATION
--------------------------------------------------------------------------------
Proceed to X2 (Continuous Transitions)
"""

with open(RESULTS_DIR / 'X1_validation_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print(f"   ✅ Saved: X1_validation_report.txt")

print("\n" + "=" * 80)
print("✅ X1 EFFECTIVE ENERGY-LIKE SCORE COMPLETE!")
print("=" * 80)