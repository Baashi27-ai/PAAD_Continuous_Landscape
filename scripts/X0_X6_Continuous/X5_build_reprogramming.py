"""
X5 — REPROGRAMMING (REBUILD)
PAAD Physics Layer v2.0 — Rebuild from Scratch

Objective:
- Compute drug-induced shifts on PAAD landscape
- Calculate reprogramming potential per drug
- No "good" or "bad" basins — just position changes

Author: Baashi
Date: 2026-08-12
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "X5_Reprogramming" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "X5_Reprogramming" / "Results"
X0_DIR = BASE / "Rebuild_PAAD_Continuous" / "X0_StateSpace" / "Results"
X1_DIR = BASE / "Rebuild_PAAD_Continuous" / "X1_EnergyLandscape" / "Results"
X3_DIR = BASE / "Rebuild_PAAD_Continuous" / "X3_DrugForces" / "Results"

CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n📊 STEP 1: Loading data...")

# Load state space (UMAP, S4 labels)
state = pd.read_csv(X0_DIR / 'X0_state_space_continuous.csv')
print(f"   State space: {state.shape}")

umap_coords = state[['UMAP1', 'UMAP2', 'UMAP3']].values
s4_labels = state['is_s4'].values
sample_ids = state['sample_id'].values

# Load energy
energy_df = pd.read_csv(X1_DIR / 'X1_energy_per_sample.csv')
energy = energy_df['energy'].values
print(f"   Energy: {len(energy)} samples")

# Load drug force vectors
force_df = pd.read_csv(X3_DIR / 'X3_drug_force_vectors.csv')
print(f"   Drug forces: {force_df.shape}")
print(f"   Drugs: {len(force_df)}")

# ============================================================================
# STEP 2: COMPUTE DRUG-INDUCED SHIFTS
# ============================================================================

print("\n📊 STEP 2: Computing drug-induced shifts...")

# Scale factor for force magnitude (to make shifts visible but realistic)
scale_factor = 0.5

# Compute shifts for each drug
drug_effects = []

for _, drug_row in force_df.iterrows():
    drug_name = drug_row['drug']
    force_vector = np.array([drug_row['force_x'], drug_row['force_y'], drug_row['force_z']])
    force_magnitude = drug_row['force_magnitude']
    
    # 🔧 FIX: Apply force to each tumor (broadcast)
    shifts = force_vector  # 1D array
    new_positions = umap_coords + shifts  # Broadcasting works: (178,3) + (3,) = (178,3)
    
    # Calculate displacement magnitude for each tumor
    displacements = np.linalg.norm(shifts, axis=None)  # Single value, same for all tumors
    displacements = np.full(len(umap_coords), displacements)  # Same displacement for all
    
    # Calculate energy change using nearest neighbor
    from scipy.spatial import KDTree
    tree = KDTree(umap_coords)
    distances, indices = tree.query(new_positions, k=1)
    new_energy = energy[indices]
    energy_change = new_energy - energy
    
    # Compute summary metrics
    mean_displacement = np.mean(displacements)
    max_displacement = np.max(displacements)
    mean_energy_change = np.mean(energy_change)
    
    # Compute direction of shift relative to S4
    # S4 centroid
    s4_mask = s4_labels == 1
    s4_centroid = np.mean(umap_coords[s4_mask], axis=0)
    non_s4_centroid = np.mean(umap_coords[~s4_mask], axis=0)
    
    # Direction from non-S4 to S4
    s4_direction = s4_centroid - non_s4_centroid
    s4_direction_norm = s4_direction / (np.linalg.norm(s4_direction) + 1e-10)
    
    # Project force onto S4 direction
    force_projection = np.dot(force_vector, s4_direction_norm)
    
    drug_effects.append({
        'drug': drug_name,
        'force_magnitude': force_magnitude,
        'mean_displacement': mean_displacement,
        'max_displacement': max_displacement,
        'mean_energy_change': mean_energy_change,
        'force_projection_s4': force_projection,
        'force_x': force_vector[0],
        'force_y': force_vector[1],
        'force_z': force_vector[2]
    })

effects_df = pd.DataFrame(drug_effects)
effects_df = effects_df.sort_values('force_magnitude', ascending=False)
print(f"   Computed effects for {len(effects_df)} drugs")

# ============================================================================
# STEP 3: COMPUTE REPROGRAMMING SCORE
# ============================================================================

print("\n📊 STEP 3: Computing reprogramming scores...")

# Reprogramming score = combination of:
# 1. Force magnitude (how strong the drug is)
# 2. Mean displacement (how much it moves tumors)
# 3. Energy change impact

# Normalize metrics
def normalize(series):
    return (series - series.min()) / (series.max() - series.min() + 1e-10)

effects_df['force_norm'] = normalize(effects_df['force_magnitude'])
effects_df['displacement_norm'] = normalize(effects_df['mean_displacement'])
effects_df['energy_change_abs_norm'] = normalize(np.abs(effects_df['mean_energy_change']))

# Reprogramming score (weighted combination)
# Higher weight on force and displacement
effects_df['reprogramming_score'] = (
    0.4 * effects_df['force_norm'] +
    0.4 * effects_df['displacement_norm'] +
    0.2 * effects_df['energy_change_abs_norm']
)

# Normalize final score to 0-1
effects_df['reprogramming_score'] = normalize(effects_df['reprogramming_score'])

# Sort by score
effects_df = effects_df.sort_values('reprogramming_score', ascending=False)

print(f"   Reprogramming score range: [{effects_df['reprogramming_score'].min():.4f}, {effects_df['reprogramming_score'].max():.4f}]")
print(f"   Reprogramming score mean: {effects_df['reprogramming_score'].mean():.4f}")

# ============================================================================
# STEP 4: SAVE OUTPUTS
# ============================================================================

print("\n📊 STEP 4: Saving outputs...")

# 4.1: Reprogramming effects
effects_df.to_csv(RESULTS_DIR / 'X5_reprogramming_effects.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_reprogramming_effects.csv'}")

# 4.2: Reprogramming scores (simplified)
scores_df = effects_df[['drug', 'force_magnitude', 'mean_displacement', 'mean_energy_change', 'reprogramming_score']]
scores_df.to_csv(RESULTS_DIR / 'X5_reprogramming_scores.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_reprogramming_scores.csv'}")

# 4.3: Top 20 reprogrammers
top20 = effects_df.head(20)
top20.to_csv(RESULTS_DIR / 'X5_top20_reprogrammers.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_top20_reprogrammers.csv'}")

# ============================================================================
# STEP 5: GENERATE VISUALIZATIONS
# ============================================================================

print("\n📊 STEP 5: Generating visualizations...")

# 5.1: Top 20 reprogrammers bar chart
fig, ax = plt.subplots(figsize=(14, 8))

top20_plot = effects_df.head(20)
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top20_plot)))
bars = ax.barh(range(len(top20_plot)), top20_plot['reprogramming_score'], color=colors)

ax.set_yticks(range(len(top20_plot)))
ax.set_yticklabels([d[:35] + '...' if len(d) > 35 else d for d in top20_plot['drug']], fontsize=9)
ax.set_xlabel('Reprogramming Score', fontsize=12)
ax.set_title('Top 20 Reprogramming Drugs', fontsize=14, fontweight='bold')
ax.invert_yaxis()

# Add force magnitude as text
for i, row in enumerate(top20_plot.iterrows()):
    idx, data = row
    ax.text(data['reprogramming_score'] + 0.02, i, f"F={data['force_magnitude']:.2f}", va='center', fontsize=8)

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X5_top_reprogrammers.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X5_top_reprogrammers.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_top_reprogrammers.png'}")

# 5.2: Reprogramming score distribution
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(effects_df['reprogramming_score'], bins=30, color='#2E86AB', edgecolor='black', alpha=0.7)
ax.axvline(effects_df['reprogramming_score'].mean(), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {effects_df["reprogramming_score"].mean():.3f}')
ax.axvline(effects_df['reprogramming_score'].median(), color='orange', linestyle='--', linewidth=2,
           label=f'Median: {effects_df["reprogramming_score"].median():.3f}')

ax.set_xlabel('Reprogramming Score')
ax.set_ylabel('Number of Drugs')
ax.set_title('Reprogramming Score Distribution')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X5_score_distribution.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X5_score_distribution.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_score_distribution.png'}")

# 5.3: Force vs Displacement scatter
fig, ax = plt.subplots(figsize=(10, 8))

sc = ax.scatter(
    effects_df['force_magnitude'],
    effects_df['mean_displacement'],
    c=effects_df['reprogramming_score'],
    cmap='viridis',
    s=50,
    alpha=0.7,
    edgecolors='black',
    linewidths=0.5
)

# Highlight top 10
top10 = effects_df.head(10)
ax.scatter(
    top10['force_magnitude'],
    top10['mean_displacement'],
    c='red',
    s=150,
    marker='D',
    edgecolors='black',
    linewidths=1,
    label='Top 10 Reprogrammers'
)

ax.set_xlabel('Force Magnitude')
ax.set_ylabel('Mean Displacement')
ax.set_title('Force vs Displacement (Color = Reprogramming Score)')
plt.colorbar(sc, ax=ax, label='Reprogramming Score')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X5_force_vs_displacement.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X5_force_vs_displacement.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_force_vs_displacement.png'}")

# 5.4: Landscape shift for top drug
fig, ax = plt.subplots(figsize=(12, 10))

# Get top drug
top_drug = effects_df.iloc[0]
force_vector = np.array([top_drug['force_x'], top_drug['force_y'], top_drug['force_z']])
shift = force_vector * 0.5

# Plot original positions
ax.scatter(
    umap_coords[:, 0], umap_coords[:, 1],
    c='blue', s=20, alpha=0.3, label='Original'
)

# Plot shifted positions
shifted_positions = umap_coords + shift
ax.scatter(
    shifted_positions[:, 0], shifted_positions[:, 1],
    c='red', s=20, alpha=0.3, label='Shifted'
)

# Plot S4 original
s4_mask = s4_labels == 1
ax.scatter(
    umap_coords[s4_mask, 0], umap_coords[s4_mask, 1],
    c='blue', s=50, marker='D', edgecolors='black', linewidths=0.5, label='S4 (Original)'
)

# Plot S4 shifted
ax.scatter(
    shifted_positions[s4_mask, 0], shifted_positions[s4_mask, 1],
    c='red', s=50, marker='D', edgecolors='black', linewidths=0.5, label='S4 (Shifted)'
)

# Plot force vector (scaled)
ax.arrow(
    np.mean(umap_coords[:, 0]), np.mean(umap_coords[:, 1]),
    force_vector[0] * 2, force_vector[1] * 2,
    head_width=0.3, head_length=0.3, fc='green', ec='green',
    linewidth=3, label='Force Direction'
)

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title(f'Landscape Shift for Top Drug: {top_drug["drug"][:50]}...\nReprogramming Score: {top_drug["reprogramming_score"]:.3f}')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X5_landscape_shift.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X5_landscape_shift.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_landscape_shift.png'}")

# ============================================================================
# STEP 6: VALIDATION REPORT
# ============================================================================

print("\n📊 STEP 6: Generating validation report...")

report = f"""
================================================================================
X5 — REPROGRAMMING (REBUILD)
VALIDATION REPORT
================================================================================

Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Drugs analyzed: {len(effects_df)}

DATA SOURCES
--------------------------------------------------------------------------------
State space: {state.shape[0]} samples
Energy: {len(energy)} samples
Drug forces: {len(force_df)} drugs

REPROGRAMMING SCORES
--------------------------------------------------------------------------------
Score range: [{effects_df['reprogramming_score'].min():.4f}, {effects_df['reprogramming_score'].max():.4f}]
Score mean: {effects_df['reprogramming_score'].mean():.4f}
Score std: {effects_df['reprogramming_score'].std():.4f}

TOP 10 REPROGRAMMERS
--------------------------------------------------------------------------------
"""

for i, row in effects_df.head(10).iterrows():
    drug_name = row['drug'][:50] + '...' if len(row['drug']) > 50 else row['drug']
    report += f"  {i+1}. {drug_name}: score = {row['reprogramming_score']:.4f}, force = {row['force_magnitude']:.4f}\n"

report += f"""
REPROGRAMMING MECHANISM
--------------------------------------------------------------------------------
Mean displacement range: [{effects_df['mean_displacement'].min():.4f}, {effects_df['mean_displacement'].max():.4f}]
Mean energy change range: [{effects_df['mean_energy_change'].min():.4f}, {effects_df['mean_energy_change'].max():.4f}]

VALIDATION STATUS
--------------------------------------------------------------------------------
[OK] State space loaded
[OK] Energy data loaded
[OK] Drug force vectors loaded
[OK] Drug-induced shifts computed
[OK] Reprogramming scores computed
[OK] Top reprogrammers identified
[OK] Visualizations generated
[OK] All outputs saved

RECOMMENDATION
--------------------------------------------------------------------------------
Proceed to X6 (Clinical Translation)
"""

with open(RESULTS_DIR / 'X5_validation_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print(f"   ✅ Saved: {RESULTS_DIR / 'X5_validation_report.txt'}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("📊 X5 REPROGRAMMING — FINAL SUMMARY")
print("=" * 80)

print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  X5 RESULTS SUMMARY                                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Drugs Analyzed: {len(effects_df)}                                          │
│  Score Range: [{effects_df['reprogramming_score'].min():.4f}, {effects_df['reprogramming_score'].max():.4f}] │
│  Score Mean: {effects_df['reprogramming_score'].mean():.4f}                    │
│                                                                         │
│  Top 5 Reprogrammers:                                                  │
""")

for i in range(min(5, len(effects_df))):
    row = effects_df.iloc[i]
    drug_name = row['drug'][:40] + '...' if len(row['drug']) > 40 else row['drug']
    print(f"    {i+1}. {drug_name}: {row['reprogramming_score']:.4f}")

print("""
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ X5 REPROGRAMMING COMPLETE!")