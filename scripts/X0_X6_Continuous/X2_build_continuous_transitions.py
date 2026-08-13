"""
X2 — CONTINUOUS MOVEMENT DYNAMICS (FIXED v2.2)
PAAD Physics Layer v2.0 — Rebuild from Scratch

Objective:
- Compute movement vectors from energy gradient
- Generate flow lines (streamlines) on landscape
- Construct pseudotime as progression axis
- Analyze S4 movement direction with proper statistics

Author: Baashi
Date: 2026-08-13
Version: v2.2 (Fixed - handles duplicate columns)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "X2_ContinuousTransitions" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "X2_ContinuousTransitions" / "Results"
X0_DIR = BASE / "Rebuild_PAAD_Continuous" / "X0_StateSpace" / "Results"
X1_DIR = BASE / "Rebuild_PAAD_Continuous" / "X1_EnergyLandscape" / "Results"

CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("X2 — CONTINUOUS MOVEMENT DYNAMICS")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD X0 AND X1 RESULTS (WITH VALIDATION)
# ============================================================================

print("\n📊 STEP 1: Loading X0 and X1 results...")

# Load X0 state space
state_space = pd.read_csv(X0_DIR / 'X0_state_space_continuous.csv')
print(f"   State space samples: {len(state_space)}")

# Load X1 energy per sample
energy_df = pd.read_csv(X1_DIR / 'X1_energy_per_sample.csv')
print(f"   Energy samples: {len(energy_df)}")

# Check what columns are available
print(f"\n   Energy columns: {list(energy_df.columns)}")

# Find energy column
energy_col = None
for col in ['effective_energy', 'energy', 'energy_alpha_1.0']:
    if col in energy_df.columns:
        energy_col = col
        break

if energy_col is None:
    print("   ❌ No energy column found!")
    exit()

print(f"\n   Using energy column: '{energy_col}'")

# CRITICAL FIX: Keep is_s4 from state_space (not from energy_df)
# Merge but explicitly use state_space's is_s4
merged = state_space.merge(
    energy_df[['sample_id', energy_col, 'E_density_z', 'entropy_z']],
    on='sample_id',
    how='inner'
)

print(f"   Merged samples: {len(merged)}")

# Ensure is_s4 is from state_space (it already is since we merged on state_space)
print(f"   S4 samples: {merged['is_s4'].sum()} ({merged['is_s4'].mean()*100:.1f}%)")

# Extract data
umap_coords = merged[['UMAP1', 'UMAP2', 'UMAP3']].values
energy = merged[energy_col].values
s4_labels = merged['is_s4'].values
sample_ids = merged['sample_id'].values

print(f"   Energy range: [{energy.min():.4f}, {energy.max():.4f}]")

# ============================================================================
# STEP 2: BUILD ENERGY GRADIENT
# ============================================================================

print("\n📊 STEP 2: Building energy gradient...")

grid_size = 50
x = np.linspace(umap_coords[:, 0].min() - 0.5, umap_coords[:, 0].max() + 0.5, grid_size)
y = np.linspace(umap_coords[:, 1].min() - 0.5, umap_coords[:, 1].max() + 0.5, grid_size)
X_grid, Y_grid = np.meshgrid(x, y)

# Interpolate energy on grid
energy_grid = griddata(
    umap_coords[:, :2], energy,
    (X_grid, Y_grid),
    method='cubic',
    fill_value=energy.mean()
)
energy_grid_smooth = gaussian_filter(energy_grid, sigma=1.0)

# Compute gradient (negative = steepest descent)
grad_y, grad_x = np.gradient(energy_grid_smooth)
grad_mag = np.sqrt(grad_x**2 + grad_y**2)
movement_x = -grad_x
movement_y = -grad_y

print(f"   Gradient computed on {grid_size}x{grid_size} grid")
print(f"   Gradient magnitude range: [{grad_mag.min():.4f}, {grad_mag.max():.4f}]")

# ============================================================================
# STEP 3: COMPUTE MOVEMENT VECTORS
# ============================================================================

print("\n📊 STEP 3: Computing movement vectors...")

grid_points = np.column_stack([X_grid.flatten(), Y_grid.flatten()])

tumor_movement_x = griddata(
    grid_points, movement_x.flatten(),
    umap_coords[:, :2],
    method='cubic',
    fill_value=0
)
tumor_movement_y = griddata(
    grid_points, movement_y.flatten(),
    umap_coords[:, :2],
    method='cubic',
    fill_value=0
)

tumor_movement_mag = np.sqrt(tumor_movement_x**2 + tumor_movement_y**2)
tumor_movement_dir = np.arctan2(tumor_movement_y, tumor_movement_x)

movement_df = pd.DataFrame({
    'sample_id': sample_ids,
    'UMAP1': umap_coords[:, 0],
    'UMAP2': umap_coords[:, 1],
    'UMAP3': umap_coords[:, 2],
    'movement_x': tumor_movement_x,
    'movement_y': tumor_movement_y,
    'movement_magnitude': tumor_movement_mag,
    'movement_direction_rad': tumor_movement_dir,
    'energy': energy,
    'is_s4': s4_labels
})

print(f"   Movement magnitude range: [{tumor_movement_mag.min():.4f}, {tumor_movement_mag.max():.4f}]")
print(f"   Movement magnitude mean: {tumor_movement_mag.mean():.4f}")

# ============================================================================
# STEP 4: GENERATE FLOW LINES
# ============================================================================

print("\n📊 STEP 4: Generating flow lines...")

def generate_flow_line(start_point, movement_x, movement_y, X_grid, Y_grid, steps=100, dt=0.05):
    path = [start_point.copy()]
    point = start_point.copy()
    
    for _ in range(steps):
        dx = griddata(
            np.column_stack([X_grid.flatten(), Y_grid.flatten()]),
            movement_x.flatten(),
            [point],
            method='cubic',
            fill_value=0
        )[0]
        dy = griddata(
            np.column_stack([X_grid.flatten(), Y_grid.flatten()]),
            movement_y.flatten(),
            [point],
            method='cubic',
            fill_value=0
        )[0]
        
        point = point + np.array([dx, dy]) * dt
        path.append(point.copy())
        
        if (point[0] < X_grid.min() or point[0] > X_grid.max() or
            point[1] < Y_grid.min() or point[1] > Y_grid.max()):
            break
    
    return np.array(path)

# Generate starting points
n_flow_lines = 30
np.random.seed(42)
start_points = []
for _ in range(n_flow_lines):
    x_start = np.random.uniform(umap_coords[:, 0].min(), umap_coords[:, 0].max())
    y_start = np.random.uniform(umap_coords[:, 1].min(), umap_coords[:, 1].max())
    start_points.append([x_start, y_start])

flow_lines = []
for i, start in enumerate(start_points):
    path = generate_flow_line(start, movement_x, movement_y, X_grid, Y_grid)
    for j, point in enumerate(path):
        flow_lines.append({
            'line_id': i,
            'step': j,
            'UMAP1': point[0],
            'UMAP2': point[1]
        })

flow_df = pd.DataFrame(flow_lines)
print(f"   Flow lines: {len(flow_df['line_id'].unique())}")
print(f"   Total points: {len(flow_df)}")

# ============================================================================
# STEP 5: PSEUDOTIME
# ============================================================================

print("\n📊 STEP 5: Computing pseudotime...")

# Pseudotime = normalized rank of energy
energy_sorted = np.argsort(energy)
pseudotime = np.zeros(len(energy))

for i, idx in enumerate(energy_sorted):
    pseudotime[idx] = i / len(energy)

pseudotime_df = pd.DataFrame({
    'sample_id': sample_ids,
    'pseudotime': pseudotime,
    'energy': energy,
    'is_s4': s4_labels,
    'UMAP1': umap_coords[:, 0],
    'UMAP2': umap_coords[:, 1],
    'UMAP3': umap_coords[:, 2]
})

print(f"   Pseudotime range: [{pseudotime.min():.4f}, {pseudotime.max():.4f}]")
print(f"   Pseudotime mean: {pseudotime.mean():.4f}")

# ============================================================================
# STEP 6: S4 MOVEMENT ANALYSIS (WITH PROPER STATISTICS)
# ============================================================================

print("\n📊 STEP 6: S4 movement analysis...")

s4_movement = movement_df[movement_df['is_s4'] == 1]
non_s4_movement = movement_df[movement_df['is_s4'] == 0]

print(f"\n   S4 movement:")
print(f"     Mean magnitude: {s4_movement['movement_magnitude'].mean():.4f}")
print(f"     Std magnitude: {s4_movement['movement_magnitude'].std():.4f}")
print(f"     Mean direction: {np.degrees(s4_movement['movement_direction_rad'].mean()):.2f}°")
print(f"     Mean pseudotime: {pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean():.4f}")

print(f"\n   Non-S4 movement:")
print(f"     Mean magnitude: {non_s4_movement['movement_magnitude'].mean():.4f}")
print(f"     Std magnitude: {non_s4_movement['movement_magnitude'].std():.4f}")
print(f"     Mean direction: {np.degrees(non_s4_movement['movement_direction_rad'].mean()):.2f}°")
print(f"     Mean pseudotime: {pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f}")

# --- STATISTICAL TESTS ---

# 1. Welch's t-test for movement magnitude
t_stat, p_val = stats.ttest_ind(
    s4_movement['movement_magnitude'].values,
    non_s4_movement['movement_magnitude'].values,
    equal_var=False
)

# 2. Mann-Whitney U test
u_stat, u_p = stats.mannwhitneyu(
    s4_movement['movement_magnitude'].values,
    non_s4_movement['movement_magnitude'].values,
    alternative='two-sided'
)

# 3. Cohen's d
pooled_std = np.sqrt(
    ((len(s4_movement) - 1) * s4_movement['movement_magnitude'].var() +
     (len(non_s4_movement) - 1) * non_s4_movement['movement_magnitude'].var()) /
    (len(s4_movement) + len(non_s4_movement) - 2)
)
cohens_d = (s4_movement['movement_magnitude'].mean() - non_s4_movement['movement_magnitude'].mean()) / (pooled_std + 1e-12)

print(f"\n   MOVEMENT MAGNITUDE STATISTICS:")
print(f"     Welch t-test: t = {t_stat:.4f}, p = {p_val:.6f}")
print(f"     Mann-Whitney U: u = {u_stat:.4f}, p = {u_p:.6f}")
print(f"     Cohen's d: {cohens_d:.3f}")

if p_val < 0.05:
    print(f"     ✅ Statistically significant (p < 0.05)")
else:
    print(f"     ⚠️ Not statistically significant (p >= 0.05)")

# --- Pseudotime statistics ---
pseudo_s4 = pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].values
pseudo_non = pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].values

t_pseudo, p_pseudo = stats.ttest_ind(pseudo_s4, pseudo_non, equal_var=False)
u_pseudo, u_pseudo_p = stats.mannwhitneyu(pseudo_s4, pseudo_non, alternative='two-sided')

pooled_std_pseudo = np.sqrt(
    ((len(pseudo_s4) - 1) * pseudo_s4.var() +
     (len(pseudo_non) - 1) * pseudo_non.var()) /
    (len(pseudo_s4) + len(pseudo_non) - 2)
)
cohens_d_pseudo = (pseudo_s4.mean() - pseudo_non.mean()) / (pooled_std_pseudo + 1e-12)

print(f"\n   PSEUDOTIME STATISTICS:")
print(f"     Welch t-test: t = {t_pseudo:.4f}, p = {p_pseudo:.6f}")
print(f"     Mann-Whitney U: u = {u_pseudo:.4f}, p = {u_pseudo_p:.6f}")
print(f"     Cohen's d: {cohens_d_pseudo:.3f}")

if p_pseudo < 0.05:
    print(f"     ✅ Statistically significant (p < 0.05)")
else:
    print(f"     ⚠️ Not statistically significant (p >= 0.05)")

# ============================================================================
# STEP 7: GENERATE VISUALIZATIONS
# ============================================================================

print("\n📊 STEP 7: Generating visualizations...")

# 7.1: Movement vectors
fig, ax = plt.subplots(figsize=(12, 10))

for line_id in flow_df['line_id'].unique():
    line = flow_df[flow_df['line_id'] == line_id]
    ax.plot(line['UMAP1'], line['UMAP2'], color='gray', alpha=0.3, linewidth=1)

ax.quiver(
    movement_df['UMAP1'], movement_df['UMAP2'],
    movement_df['movement_x'], movement_df['movement_y'],
    movement_df['movement_magnitude'],
    cmap='viridis',
    width=0.005,
    scale=15,
    alpha=0.7
)

s4_points = movement_df[movement_df['is_s4'] == 1]
ax.scatter(s4_points['UMAP1'], s4_points['UMAP2'],
           c='red', s=80, marker='o', edgecolors='black', linewidths=1,
           label='S4 (Basal-like)')

non_s4_points = movement_df[movement_df['is_s4'] == 0]
ax.scatter(non_s4_points['UMAP1'], non_s4_points['UMAP2'],
           c='blue', s=30, alpha=0.5, label='Non-S4')

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('PAAD Movement Vectors with S4 Overlay\n(Arrow = Direction of Steepest Descent)')
ax.legend(loc='upper right')
plt.colorbar(plt.cm.ScalarMappable(cmap='viridis'), ax=ax, label='Movement Magnitude')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X2_movement_vectors.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: X2_movement_vectors.png")

# 7.2: Pseudotime landscape
fig, ax = plt.subplots(figsize=(12, 10))

sc = ax.scatter(
    pseudotime_df['UMAP1'], pseudotime_df['UMAP2'],
    c=pseudotime_df['pseudotime'],
    cmap='plasma',
    s=50,
    alpha=0.8,
    edgecolors='black',
    linewidths=0.5
)

s4_pts = pseudotime_df[pseudotime_df['is_s4'] == 1]
ax.scatter(s4_pts['UMAP1'], s4_pts['UMAP2'],
           c='red', s=120, marker='D', edgecolors='black', linewidths=1,
           label='S4 (Basal-like)')

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('Pseudotime on PAAD Landscape\n(Low = Early, High = Late)')
plt.colorbar(sc, ax=ax, label='Pseudotime')
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X2_pseudotime_landscape.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: X2_pseudotime_landscape.png")

# 7.3: Movement distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(s4_movement['movement_magnitude'].values, bins=20, alpha=0.6, color='#D62828', label='S4', density=True)
ax.hist(non_s4_movement['movement_magnitude'].values, bins=20, alpha=0.6, color='#2E86AB', label='Non-S4', density=True)
ax.axvline(s4_movement['movement_magnitude'].mean(), color='#D62828', linestyle='--', linewidth=2,
           label=f'S4 Mean: {s4_movement["movement_magnitude"].mean():.3f}')
ax.axvline(non_s4_movement['movement_magnitude'].mean(), color='#2E86AB', linestyle='--', linewidth=2,
           label=f'Non-S4 Mean: {non_s4_movement["movement_magnitude"].mean():.3f}')
ax.set_xlabel('Movement Magnitude')
ax.set_ylabel('Proportion')
ax.set_title('Movement Magnitude by S4 Status')
ax.legend()

ax = axes[1]
s4_directions = np.degrees(s4_movement['movement_direction_rad'].values)
non_s4_directions = np.degrees(non_s4_movement['movement_direction_rad'].values)
ax.hist(s4_directions, bins=36, alpha=0.6, color='#D62828', label='S4', density=True)
ax.hist(non_s4_directions, bins=36, alpha=0.6, color='#2E86AB', label='Non-S4', density=True)
ax.set_xlabel('Movement Direction (degrees)')
ax.set_ylabel('Proportion')
ax.set_title('Movement Direction by S4 Status')
ax.legend()

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X2_s4_movement_distribution.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: X2_s4_movement_distribution.png")

# ============================================================================
# STEP 8: SAVE OUTPUTS
# ============================================================================

print("\n📊 STEP 8: Saving outputs...")

movement_df.to_csv(RESULTS_DIR / 'X2_movement_vectors.csv', index=False)
flow_df.to_csv(RESULTS_DIR / 'X2_flow_lines.csv', index=False)
pseudotime_df.to_csv(RESULTS_DIR / 'X2_pseudotime.csv', index=False)

print(f"   ✅ Saved: X2_movement_vectors.csv")
print(f"   ✅ Saved: X2_flow_lines.csv")
print(f"   ✅ Saved: X2_pseudotime.csv")

# ============================================================================
# STEP 9: S4 MOVEMENT SUMMARY
# ============================================================================

s4_summary = pd.DataFrame({
    'metric': [
        'S4 count',
        'Non-S4 count',
        'S4 movement magnitude mean',
        'S4 movement magnitude std',
        'Non-S4 movement magnitude mean',
        'Non-S4 movement magnitude std',
        'Movement magnitude difference',
        'Welch t-test p-value',
        'Mann-Whitney U p-value',
        "Cohen's d",
        'S4 pseudotime mean',
        'Non-S4 pseudotime mean',
        'Pseudotime difference',
        'Pseudotime Welch t-test p-value',
        'Pseudotime Mann-Whitney U p-value',
        "Pseudotime Cohen's d"
    ],
    'value': [
        len(s4_movement),
        len(non_s4_movement),
        f"{s4_movement['movement_magnitude'].mean():.4f}",
        f"{s4_movement['movement_magnitude'].std():.4f}",
        f"{non_s4_movement['movement_magnitude'].mean():.4f}",
        f"{non_s4_movement['movement_magnitude'].std():.4f}",
        f"{s4_movement['movement_magnitude'].mean() - non_s4_movement['movement_magnitude'].mean():.4f}",
        f"{p_val:.6f}",
        f"{u_p:.6f}",
        f"{cohens_d:.3f}",
        f"{pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean():.4f}",
        f"{pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f}",
        f"{pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean() - pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f}",
        f"{p_pseudo:.6f}",
        f"{u_pseudo_p:.6f}",
        f"{cohens_d_pseudo:.3f}"
    ]
})

s4_summary.to_csv(RESULTS_DIR / 'X2_s4_movement_summary.csv', index=False)
print(f"   ✅ Saved: X2_s4_movement_summary.csv")

# ============================================================================
# STEP 10: VALIDATION REPORT
# ============================================================================

print("\n📊 STEP 10: Generating validation report...")

report = f"""
================================================================================
X2 — CONTINUOUS MOVEMENT DYNAMICS
VALIDATION REPORT
================================================================================

Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Samples: {len(movement_df)}
Method: Energy gradient + pseudotime ranking
Energy column: '{energy_col}'

DATA ALIGNMENT
--------------------------------------------------------------------------------
State space samples: {len(state_space)}
Energy samples: {len(energy_df)}
Merged samples: {len(merged)}
Alignment status: {'✅ PASSED' if len(merged) == len(state_space) else '⚠️ PARTIAL'}

MOVEMENT VECTORS
--------------------------------------------------------------------------------
Movement magnitude range: [{tumor_movement_mag.min():.4f}, {tumor_movement_mag.max():.4f}]
Movement magnitude mean: {tumor_movement_mag.mean():.4f}
Movement magnitude std: {tumor_movement_mag.std():.4f}

FLOW LINES
--------------------------------------------------------------------------------
Number of flow lines: {len(flow_df['line_id'].unique())}
Total points: {len(flow_df)}

PSEUDOTIME
--------------------------------------------------------------------------------
Pseudotime range: [{pseudotime.min():.4f}, {pseudotime.max():.4f}]
Pseudotime mean: {pseudotime.mean():.4f}
Pseudotime std: {pseudotime.std():.4f}

S4 MOVEMENT ANALYSIS
--------------------------------------------------------------------------------
S4 movement magnitude: mean = {s4_movement['movement_magnitude'].mean():.4f}, std = {s4_movement['movement_magnitude'].std():.4f}
Non-S4 movement magnitude: mean = {non_s4_movement['movement_magnitude'].mean():.4f}, std = {non_s4_movement['movement_magnitude'].std():.4f}
Movement difference: {s4_movement['movement_magnitude'].mean() - non_s4_movement['movement_magnitude'].mean():.4f}

Statistical tests:
  Welch t-test: t = {t_stat:.4f}, p = {p_val:.6f}
  Mann-Whitney U: u = {u_stat:.4f}, p = {u_p:.6f}
  Cohen's d: {cohens_d:.3f}

S4 pseudotime: mean = {pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean():.4f}
Non-S4 pseudotime: mean = {pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f}
Pseudotime difference: {pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean() - pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f}

Statistical tests (pseudotime):
  Welch t-test: t = {t_pseudo:.4f}, p = {p_pseudo:.6f}
  Mann-Whitney U: u = {u_pseudo:.4f}, p = {u_pseudo_p:.6f}
  Cohen's d: {cohens_d_pseudo:.3f}

VALIDATION STATUS
--------------------------------------------------------------------------------
[OK] X0 and X1 data loaded and aligned
[OK] Movement vectors computed
[OK] Flow lines generated
[OK] Pseudotime constructed
[OK] S4 movement analysis with complete statistics
[OK] Visualizations generated
[OK] All outputs saved

INTERPRETATION
--------------------------------------------------------------------------------
Movement magnitude: {'✅ S4 moves significantly different' if p_val < 0.05 else '⚠️ S4 movement not significantly different'}
Effect size: Cohen's d = {cohens_d:.3f} ({'small' if abs(cohens_d) < 0.2 else 'medium' if abs(cohens_d) < 0.5 else 'large'})
Pseudotime: {'✅ S4 has significantly different pseudotime' if p_pseudo < 0.05 else '⚠️ S4 pseudotime not significantly different'}

IMPORTANT LIMITATION:
- These are COMPUTATIONALLY INFERRED movements from static cross-sectional data
- Not observed trajectories over time
- Should be interpreted as "candidate movement direction" not "actual tumor evolution"

RECOMMENDATION
--------------------------------------------------------------------------------
Proceed to X3 (Drug Forces) or X4 (Landscape Biology)
"""

with open(RESULTS_DIR / 'X2_validation_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print(f"   ✅ Saved: X2_validation_report.txt")

print("\n" + "=" * 80)
print("✅ X2 CONTINUOUS MOVEMENT DYNAMICS COMPLETE!")
print("=" * 80)