"""
X2 — CONTINUOUS TRANSITIONS
PAAD Physics Layer v2.0 — Rebuild from Scratch

Objective:
- Compute movement vectors from energy gradient
- Generate flow lines (streamlines) on landscape
- Calculate transition probabilities via Langevin dynamics
- Construct pseudotime as progression axis
- Analyze S4 movement direction

Author: Baashi
Date: 2026-08-11
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from scipy.integrate import odeint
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

# Create directories
CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD X0 AND X1 RESULTS
# ============================================================================

print("\n📊 STEP 1: Loading X0 and X1 results...")

# Load X0 state space
state_space = pd.read_csv(X0_DIR / 'X0_state_space_continuous.csv')
print(f"   State space samples: {len(state_space)}")

# Load X1 energy per sample
energy_df = pd.read_csv(X1_DIR / 'X1_energy_per_sample.csv')
print(f"   Energy samples: {len(energy_df)}")

# Load X1 energy surface
surface_df = pd.read_csv(X1_DIR / 'X1_energy_surface.csv')
print(f"   Energy surface: {surface_df.shape}")

# Merge data
merged = state_space.merge(
    energy_df[['sample_id', 'energy', 'entropy', 'E_density']],
    on='sample_id',
    how='inner'
)

print(f"   Merged samples: {len(merged)}")

# Extract data
umap_coords = merged[['UMAP1', 'UMAP2', 'UMAP3']].values
energy = merged['energy'].values
s4_labels = merged['is_s4'].values
sample_ids = merged['sample_id'].values

print(f"   S4 samples: {sum(s4_labels)} ({sum(s4_labels)/len(s4_labels)*100:.1f}%)")

# ============================================================================
# STEP 2: BUILD ENERGY GRADIENT
# ============================================================================

print("\n📊 STEP 2: Building energy gradient...")

# Create grid for interpolation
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

# Smooth the surface
energy_grid_smooth = gaussian_filter(energy_grid, sigma=1.0)

# Compute gradient
grad_y, grad_x = np.gradient(energy_grid_smooth)
grad_mag = np.sqrt(grad_x**2 + grad_y**2)

# Compute movement direction (negative gradient = steepest descent)
movement_x = -grad_x
movement_y = -grad_y

print(f"   Gradient computed on {grid_size}x{grid_size} grid")
print(f"   Gradient magnitude range: [{grad_mag.min():.4f}, {grad_mag.max():.4f}]")

# ============================================================================
# STEP 3: COMPUTE MOVEMENT VECTORS FOR EACH TUMOR
# ============================================================================

print("\n📊 STEP 3: Computing movement vectors for each tumor...")

# Create interpolator for gradient fields
points = np.column_stack([X_grid.flatten(), Y_grid.flatten()])

# Interpolate movement vectors at tumor positions
tumor_movement_x = griddata(
    points, movement_x.flatten(),
    umap_coords[:, :2],
    method='cubic',
    fill_value=0
)

tumor_movement_y = griddata(
    points, movement_y.flatten(),
    umap_coords[:, :2],
    method='cubic',
    fill_value=0
)

# Compute movement magnitude and direction
tumor_movement_mag = np.sqrt(tumor_movement_x**2 + tumor_movement_y**2)
tumor_movement_dir = np.arctan2(tumor_movement_y, tumor_movement_x)

# Create movement vectors DataFrame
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
# STEP 4: GENERATE FLOW LINES (STREAMLINES)
# ============================================================================

print("\n📊 STEP 4: Generating flow lines...")

def generate_flow_line(start_point, movement_x, movement_y, X_grid, Y_grid, steps=100, dt=0.05):
    """Generate a flow line from a starting point following the gradient."""
    path = [start_point.copy()]
    point = start_point.copy()
    
    for _ in range(steps):
        # Interpolate movement at current point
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
        
        # Update point
        point = point + np.array([dx, dy]) * dt
        path.append(point.copy())
        
        # Stop if out of bounds
        if (point[0] < X_grid.min() or point[0] > X_grid.max() or
            point[1] < Y_grid.min() or point[1] > Y_grid.max()):
            break
    
    return np.array(path)

# Generate starting points for flow lines
n_flow_lines = 30
start_points = []

# Random starting points across the landscape
np.random.seed(42)
for _ in range(n_flow_lines):
    x_start = np.random.uniform(umap_coords[:, 0].min(), umap_coords[:, 0].max())
    y_start = np.random.uniform(umap_coords[:, 1].min(), umap_coords[:, 1].max())
    start_points.append([x_start, y_start])

# Generate flow lines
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
print(f"   Flow lines generated: {len(flow_df['line_id'].unique())}")
print(f"   Total points: {len(flow_df)}")

# ============================================================================
# ============================================================================
# STEP 5: LANGEVIN DYNAMICS (OPTIMIZED — FASTER)
# ============================================================================

print("\n📊 STEP 5: Computing transition probabilities via Langevin dynamics (OPTIMIZED)...")

def langevin_simulation_fast(start_point, movement_x, movement_y, X_grid, Y_grid,
                            noise_scale=0.1, steps=30, dt=0.05, n_simulations=10):
    """Run Langevin dynamics simulation from a starting point (FAST version)."""
    trajectories = []
    
    # Pre-compute grid points for interpolation
    grid_points = np.column_stack([X_grid.flatten(), Y_grid.flatten()])
    movement_x_flat = movement_x.flatten()
    movement_y_flat = movement_y.flatten()
    
    for _ in range(n_simulations):
        path = [start_point.copy()]
        point = start_point.copy()
        
        for _ in range(steps):
            # Find nearest grid point for fast interpolation
            dists = np.sqrt((grid_points[:, 0] - point[0])**2 + (grid_points[:, 1] - point[1])**2)
            nearest_idx = np.argmin(dists)
            
            # Use nearest neighbor interpolation (FAST)
            dx_drift = movement_x_flat[nearest_idx]
            dy_drift = movement_y_flat[nearest_idx]
            
            # Random noise
            noise_x = np.random.normal(0, noise_scale)
            noise_y = np.random.normal(0, noise_scale)
            
            # Update point
            point = point + np.array([dx_drift, dy_drift]) * dt + np.array([noise_x, noise_y]) * np.sqrt(dt)
            path.append(point.copy())
        
        trajectories.append(np.array(path))
    
    return trajectories

# Define regions based on density peaks
peaks = pd.read_csv(X0_DIR / 'X0_density_peaks.csv')
peak_coords = peaks[['UMAP1', 'UMAP2']].values

# Use top 6 peaks for regions (reduced from 10)
peak_coords = peak_coords[:6]

# Assign each tumor to nearest peak
distances = cdist(umap_coords[:, :2], peak_coords)
nearest_peak = np.argmin(distances, axis=1)

# Compute transition probabilities via Langevin (FAST)
print(f"   Running Langevin simulations for {len(umap_coords)} tumors...")
print(f"   Number of regions: {len(peak_coords)}")
print(f"   Sims per tumor: 10, Steps: 30")

transition_probs = []
for i, point in enumerate(umap_coords[:, :2]):
    # Run Langevin simulation (FAST)
    trajs = langevin_simulation_fast(
        point, movement_x, movement_y, X_grid, Y_grid,
        noise_scale=0.1, steps=30, dt=0.05, n_simulations=10
    )
    
    # Count final positions in each region
    end_positions = [traj[-1] for traj in trajs]
    end_distances = cdist(end_positions, peak_coords)
    end_peaks = np.argmin(end_distances, axis=1)
    
    # Compute probabilities
    probs = np.zeros(len(peak_coords))
    for p in end_peaks:
        probs[p] += 1
    probs = probs / len(trajs)
    
    # Store probabilities
    row = {'sample_id': sample_ids[i], 'is_s4': s4_labels[i]}
    for j in range(len(peak_coords)):
        row[f'region_{j}_prob'] = probs[j]
    transition_probs.append(row)
    
    # Progress indicator
    if (i + 1) % 20 == 0:
        print(f"   Processed {i+1}/{len(umap_coords)} tumors...")

transition_df = pd.DataFrame(transition_probs)
print(f"   Transition probabilities computed for {len(transition_df)} samples")
# ============================================================================
# STEP 6: COMPUTE PSEUDOTIME
# ============================================================================

print("\n📊 STEP 6: Computing pseudotime...")

# Pseudotime = normalized rank of energy (low energy = early, high energy = late)
energy_sorted = np.argsort(energy)
pseudotime = np.zeros(len(energy))

for i, idx in enumerate(energy_sorted):
    pseudotime[idx] = i / len(energy)

# Create pseudotime DataFrame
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
# STEP 7: S4 MOVEMENT ANALYSIS
# ============================================================================

print("\n📊 STEP 7: S4 movement analysis...")

# Separate S4 and Non-S4
s4_movement = movement_df[movement_df['is_s4'] == 1]
non_s4_movement = movement_df[movement_df['is_s4'] == 0]

print(f"\n   S4 movement:")
print(f"     Mean magnitude: {s4_movement['movement_magnitude'].mean():.4f}")
print(f"     Mean direction: {np.degrees(s4_movement['movement_direction_rad'].mean()):.2f}°")
print(f"     Mean energy: {s4_movement['energy'].mean():.4f}")
print(f"     Mean pseudotime: {pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean():.4f}")

print(f"\n   Non-S4 movement:")
print(f"     Mean magnitude: {non_s4_movement['movement_magnitude'].mean():.4f}")
print(f"     Mean direction: {np.degrees(non_s4_movement['movement_direction_rad'].mean()):.2f}°")
print(f"     Mean energy: {non_s4_movement['energy'].mean():.4f}")
print(f"     Mean pseudotime: {pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f}")

# Statistical test
from scipy import stats
t_stat, p_val = stats.ttest_ind(
    s4_movement['movement_magnitude'].values,
    non_s4_movement['movement_magnitude'].values,
    equal_var=False
)

print(f"\n   Movement magnitude t-test: t = {t_stat:.4f}, p = {p_val:.6f}")

# S4 movement direction distribution
s4_directions = np.degrees(s4_movement['movement_direction_rad'].values)
non_s4_directions = np.degrees(non_s4_movement['movement_direction_rad'].values)

# ============================================================================
# STEP 8: GENERATE VISUALIZATIONS
# ============================================================================

print("\n📊 STEP 8: Generating visualizations...")

# 8.1: Movement vectors on landscape
fig, ax = plt.subplots(figsize=(12, 10))

# Plot flow lines
for line_id in flow_df['line_id'].unique():
    line = flow_df[flow_df['line_id'] == line_id]
    ax.plot(line['UMAP1'], line['UMAP2'], color='gray', alpha=0.3, linewidth=1)

# Plot movement vectors (quiver)
ax.quiver(
    movement_df['UMAP1'], movement_df['UMAP2'],
    movement_df['movement_x'], movement_df['movement_y'],
    movement_df['movement_magnitude'],
    cmap='viridis',
    width=0.005,
    scale=15,
    alpha=0.7
)

# Plot S4 tumors
s4_points = movement_df[movement_df['is_s4'] == 1]
ax.scatter(
    s4_points['UMAP1'], s4_points['UMAP2'],
    c='red', s=80, marker='o', edgecolors='black', linewidths=1,
    label='S4 (Basal-like)'
)

# Plot Non-S4 tumors
non_s4_points = movement_df[movement_df['is_s4'] == 0]
ax.scatter(
    non_s4_points['UMAP1'], non_s4_points['UMAP2'],
    c='blue', s=30, alpha=0.5, label='Non-S4'
)

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('PAAD Movement Vectors with S4 Overlay')
ax.legend(loc='upper right')
plt.colorbar(plt.cm.ScalarMappable(cmap='viridis'), ax=ax, label='Movement Magnitude')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X2_movement_vectors.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X2_movement_vectors.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X2_movement_vectors.png'}")

# 8.2: Pseudotime landscape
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

# Highlight S4
s4_pts = pseudotime_df[pseudotime_df['is_s4'] == 1]
ax.scatter(
    s4_pts['UMAP1'], s4_pts['UMAP2'],
    c='red', s=120, marker='D', edgecolors='black', linewidths=1,
    label='S4 (Basal-like)'
)

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('Pseudotime on PAAD Landscape\n(Low = Early, High = Late)')
plt.colorbar(sc, ax=ax, label='Pseudotime')
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X2_pseudotime_landscape.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X2_pseudotime_landscape.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X2_pseudotime_landscape.png'}")

# 8.3: S4 movement direction histogram
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram of movement magnitudes
ax = axes[0]
ax.hist(
    s4_movement['movement_magnitude'].values,
    bins=20, alpha=0.6, color='#D62828', label='S4', density=True
)
ax.hist(
    non_s4_movement['movement_magnitude'].values,
    bins=20, alpha=0.6, color='#2E86AB', label='Non-S4', density=True
)
ax.axvline(s4_movement['movement_magnitude'].mean(), color='#D62828', linestyle='--', linewidth=2, label=f'S4 Mean: {s4_movement["movement_magnitude"].mean():.3f}')
ax.axvline(non_s4_movement['movement_magnitude'].mean(), color='#2E86AB', linestyle='--', linewidth=2, label=f'Non-S4 Mean: {non_s4_movement["movement_magnitude"].mean():.3f}')
ax.set_xlabel('Movement Magnitude')
ax.set_ylabel('Proportion')
ax.set_title('Movement Magnitude by S4 Status')
ax.legend()

# Histogram of movement directions
ax = axes[1]
ax.hist(
    s4_directions,
    bins=36, alpha=0.6, color='#D62828', label='S4', density=True
)
ax.hist(
    non_s4_directions,
    bins=36, alpha=0.6, color='#2E86AB', label='Non-S4', density=True
)
ax.set_xlabel('Movement Direction (degrees)')
ax.set_ylabel('Proportion')
ax.set_title('Movement Direction by S4 Status')
ax.legend()

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X2_s4_movement_distribution.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X2_s4_movement_distribution.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X2_s4_movement_distribution.png'}")

# ============================================================================
# STEP 9: SAVE OUTPUTS
# ============================================================================

print("\n📊 STEP 9: Saving outputs...")

# 9.1: Movement vectors
movement_df.to_csv(RESULTS_DIR / 'X2_movement_vectors.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X2_movement_vectors.csv'}")

# 9.2: Flow lines
flow_df.to_csv(RESULTS_DIR / 'X2_flow_lines.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X2_flow_lines.csv'}")

# 9.3: Transition probabilities
transition_df.to_csv(RESULTS_DIR / 'X2_transition_probabilities.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X2_transition_probabilities.csv'}")

# 9.4: Pseudotime
pseudotime_df.to_csv(RESULTS_DIR / 'X2_pseudotime.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X2_pseudotime.csv'}")

# 9.5: S4 movement summary
s4_movement_summary = {
    'metric': [
        'S4 movement magnitude mean',
        'S4 movement magnitude std',
        'Non-S4 movement magnitude mean',
        'Non-S4 movement magnitude std',
        'S4 pseudotime mean',
        'Non-S4 pseudotime mean',
        'S4 energy mean',
        'Non-S4 energy mean',
        't-test p-value (magnitude)'
    ],
    'value': [
        f"{s4_movement['movement_magnitude'].mean():.4f}",
        f"{s4_movement['movement_magnitude'].std():.4f}",
        f"{non_s4_movement['movement_magnitude'].mean():.4f}",
        f"{non_s4_movement['movement_magnitude'].std():.4f}",
        f"{pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean():.4f}",
        f"{pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f}",
        f"{s4_movement['energy'].mean():.4f}",
        f"{non_s4_movement['energy'].mean():.4f}",
        f"{p_val:.6f}"
    ]
}

s4_summary_df = pd.DataFrame(s4_movement_summary)
s4_summary_df.to_csv(RESULTS_DIR / 'X2_s4_movement_summary.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X2_s4_movement_summary.csv'}")

# ============================================================================
# STEP 10: VALIDATION REPORT
# ============================================================================

print("\n📊 STEP 10: Generating validation report...")

report = f"""
================================================================================
X2 — CONTINUOUS TRANSITIONS
VALIDATION REPORT
================================================================================

Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Samples: {len(movement_df)}
Grid size: {grid_size}x{grid_size}

MOVEMENT VECTORS
--------------------------------------------------------------------------------
Movement magnitude range: [{tumor_movement_mag.min():.4f}, {tumor_movement_mag.max():.4f}]
Movement magnitude mean: {tumor_movement_mag.mean():.4f}
Movement magnitude std: {tumor_movement_mag.std():.4f}

FLOW LINES
--------------------------------------------------------------------------------
Number of flow lines: {len(flow_df['line_id'].unique())}
Total points: {len(flow_df)}

TRANSITION PROBABILITIES
--------------------------------------------------------------------------------
Number of regions: {len(peak_coords)}
Samples with transitions: {len(transition_df)}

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
t-test p-value: {p_val:.6f}

S4 pseudotime: mean = {pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean():.4f}
Non-S4 pseudotime: mean = {pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f}

VALIDATION STATUS
--------------------------------------------------------------------------------
[OK] Movement vectors computed for {len(movement_df)} samples
[OK] Flow lines generated ({len(flow_df['line_id'].unique())} lines)
[OK] Transition probabilities computed
[OK] Pseudotime constructed
[OK] S4 movement analysis completed
[OK] Visualizations generated
[OK] All outputs saved

RECOMMENDATION
--------------------------------------------------------------------------------
Proceed to X3 (Drug Forces) or X4 (Landscape Biology)
"""

# Save report
with open(RESULTS_DIR / 'X2_validation_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print(f"   ✅ Saved: {RESULTS_DIR / 'X2_validation_report.txt'}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("📊 X2 CONTINUOUS TRANSITIONS — FINAL SUMMARY")
print("=" * 80)

print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  X2 RESULTS SUMMARY                                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Samples: {len(movement_df)}                                                       │
│  Flow lines: {len(flow_df['line_id'].unique())}                                         │
│  Regions: {len(peak_coords)}                                            │
│                                                                         │
│  Movement:                                                             │
│    Magnitude range: [{tumor_movement_mag.min():.4f}, {tumor_movement_mag.max():.4f}] │
│    Magnitude mean: {tumor_movement_mag.mean():.4f}                     │
│                                                                         │
│  Pseudotime:                                                           │
│    Range: [{pseudotime.min():.4f}, {pseudotime.max():.4f}]             │
│    Mean: {pseudotime.mean():.4f}                                       │
│                                                                         │
│  S4 Movement:                                                          │
│    S4 magnitude: {s4_movement['movement_magnitude'].mean():.4f}        │
│    Non-S4 magnitude: {non_s4_movement['movement_magnitude'].mean():.4f}│
│    Difference: {s4_movement['movement_magnitude'].mean() - non_s4_movement['movement_magnitude'].mean():.4f} │
│    t-test p-value: {p_val:.6f}                                         │
│                                                                         │
│  S4 Pseudotime:                                                        │
│    S4: {pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean():.4f} │
│    Non-S4: {pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f} │
│    Difference: {pseudotime_df[pseudotime_df['is_s4'] == 1]['pseudotime'].mean() - pseudotime_df[pseudotime_df['is_s4'] == 0]['pseudotime'].mean():.4f} │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ X2 CONTINUOUS TRANSITIONS COMPLETE!")