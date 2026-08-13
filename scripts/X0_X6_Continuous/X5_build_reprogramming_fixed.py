"""
X5 — CANDIDATE PERTURBATION ANALYSIS (REBUILD - FIXED)
PAAD Physics Layer v2.0 — Rebuild from Scratch

Objective:
- Compute drug-induced shifts on PAAD landscape
- Calculate candidate perturbation potential per drug
- Rank drugs by ability to perturb the landscape
- NOTE: These are COMPUTATIONAL predictions, not actual reprogramming

Author: Baashi
Date: 2026-08-13
Version: v2.0 (Fixed - alignment, displacement, naming)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr
from statsmodels.stats.multitest import fdrcorrection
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

print("=" * 80)
print("X5 — CANDIDATE PERTURBATION ANALYSIS")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD DATA WITH ALIGNMENT VALIDATION
# ============================================================================

print("\n📊 STEP 1: Loading data...")

# Load state space (UMAP, S4 labels)
state = pd.read_csv(X0_DIR / 'X0_state_space_continuous.csv')
print(f"   State space: {state.shape}")

# Load energy with alignment
energy_df = pd.read_csv(X1_DIR / 'X1_energy_per_sample.csv')
print(f"   Energy: {energy_df.shape}")

# CRITICAL: Align energy with state
state_aligned = state.merge(
    energy_df[['sample_id', 'effective_energy']],
    on='sample_id',
    how='inner'
)

print(f"   Aligned samples: {len(state_aligned)}")
assert len(state_aligned) == len(state), "Sample count mismatch!"

# Extract aligned data
umap_coords = state_aligned[['UMAP1', 'UMAP2', 'UMAP3']].values
energy = state_aligned['effective_energy'].values
s4_labels = state_aligned['is_s4'].values
sample_ids = state_aligned['sample_id'].values

print(f"   S4 samples: {sum(s4_labels)} ({sum(s4_labels)/len(s4_labels)*100:.1f}%)")

# Load drug force vectors
force_df = pd.read_csv(X3_DIR / 'X3_drug_force_vectors.csv')
print(f"   Drug forces: {force_df.shape}")
print(f"   Drugs: {len(force_df)}")

# ============================================================================
# STEP 2: COMPUTE DRUG-INDUCED SHIFTS (FIXED)
# ============================================================================

print("\n📊 STEP 2: Computing drug-induced shifts...")

# Scale factor for force magnitude (to make shifts visible but realistic)
scale_factor = 0.5

# S4 centroid for direction analysis
s4_mask = s4_labels == 1
s4_centroid = np.mean(umap_coords[s4_mask], axis=0)
non_s4_centroid = np.mean(umap_coords[~s4_mask], axis=0)

# Direction from non-S4 to S4
s4_direction = s4_centroid - non_s4_centroid
s4_direction_norm = s4_direction / (np.linalg.norm(s4_direction) + 1e-10)

# Compute shifts for each drug
drug_effects = []

for _, drug_row in force_df.iterrows():
    drug_name = drug_row['drug']
    force_vector = np.array([drug_row['force_x'], drug_row['force_y'], drug_row['force_z']])
    force_magnitude = drug_row['force_magnitude']
    
    # Apply force to each tumor (broadcast)
    new_positions = umap_coords + force_vector * scale_factor  # (178,3) + (3,) = (178,3)
    
    # Calculate displacement for EACH tumor (FIXED)
    displacements = np.linalg.norm(new_positions - umap_coords, axis=1)
    
    # Calculate energy change using nearest neighbor
    from scipy.spatial import KDTree
    tree = KDTree(umap_coords)
    distances, indices = tree.query(new_positions, k=1)
    new_energy = energy[indices]
    energy_change = new_energy - energy
    
    # Compute summary metrics
    mean_displacement = np.mean(displacements)
    max_displacement = np.max(displacements)
    std_displacement = np.std(displacements)
    mean_energy_change = np.mean(energy_change)
    std_energy_change = np.std(energy_change)
    
    # Project force onto S4 direction
    force_projection = np.dot(force_vector, s4_direction_norm)
    
    # Force alignment with S4 (cosine similarity)
    force_norm = np.linalg.norm(force_vector)
    if force_norm > 0:
        s4_alignment = np.dot(force_vector, s4_direction_norm) / force_norm
    else:
        s4_alignment = 0
    
    drug_effects.append({
        'drug': drug_name,
        'force_magnitude': force_magnitude,
        'mean_displacement': mean_displacement,
        'std_displacement': std_displacement,
        'max_displacement': max_displacement,
        'mean_energy_change': mean_energy_change,
        'std_energy_change': std_energy_change,
        'force_projection_s4': force_projection,
        's4_alignment': s4_alignment,
        'force_x': force_vector[0],
        'force_y': force_vector[1],
        'force_z': force_vector[2]
    })

effects_df = pd.DataFrame(drug_effects)
effects_df = effects_df.sort_values('force_magnitude', ascending=False)
print(f"   Computed effects for {len(effects_df)} drugs")

# ============================================================================
# STEP 3: COMPUTE PERTURBATION SCORE (FIXED NAMING)
# ============================================================================

print("\n📊 STEP 3: Computing candidate perturbation scores...")

# Normalize metrics
def normalize(series):
    if series.max() == series.min():
        return np.zeros_like(series)
    return (series - series.min()) / (series.max() - series.min() + 1e-10)

effects_df['force_norm'] = normalize(effects_df['force_magnitude'])
effects_df['displacement_norm'] = normalize(effects_df['mean_displacement'])
effects_df['energy_change_abs_norm'] = normalize(np.abs(effects_df['mean_energy_change']))
effects_df['s4_alignment_norm'] = normalize(effects_df['s4_alignment'])

# Perturbation score (weighted combination)
# Higher weight on force and displacement (for landscape perturbation)
# S4 alignment is a bonus (if it pushes toward S4)
effects_df['perturbation_score'] = (
    0.35 * effects_df['force_norm'] +
    0.35 * effects_df['displacement_norm'] +
    0.15 * effects_df['energy_change_abs_norm'] +
    0.15 * effects_df['s4_alignment_norm']
)

# Normalize final score to 0-1
effects_df['perturbation_score'] = normalize(effects_df['perturbation_score'])

# Sort by score
effects_df = effects_df.sort_values('perturbation_score', ascending=False)

print(f"   Perturbation score range: [{effects_df['perturbation_score'].min():.4f}, {effects_df['perturbation_score'].max():.4f}]")
print(f"   Perturbation score mean: {effects_df['perturbation_score'].mean():.4f}")

# Statistical summary of top vs bottom
top_quarter = effects_df.head(len(effects_df)//4)
bottom_quarter = effects_df.tail(len(effects_df)//4)

print(f"\n   Top 25% vs Bottom 25% comparison:")
print(f"     Top 25% mean score: {top_quarter['perturbation_score'].mean():.4f}")
print(f"     Bottom 25% mean score: {bottom_quarter['perturbation_score'].mean():.4f}")

# ============================================================================
# STEP 4: SAVE OUTPUTS
# ============================================================================

print("\n📊 STEP 4: Saving outputs...")

# 4.1: Perturbation effects
effects_df.to_csv(RESULTS_DIR / 'X5_perturbation_effects.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_perturbation_effects.csv'}")

# 4.2: Perturbation scores (simplified)
scores_df = effects_df[['drug', 'force_magnitude', 'mean_displacement', 'mean_energy_change', 's4_alignment', 'perturbation_score']]
scores_df.to_csv(RESULTS_DIR / 'X5_perturbation_scores.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_perturbation_scores.csv'}")

# 4.3: Top 20 candidates
top20 = effects_df.head(20)
top20.to_csv(RESULTS_DIR / 'X5_top20_candidates.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_top20_candidates.csv'}")

# ============================================================================
# STEP 5: GENERATE VISUALIZATIONS
# ============================================================================

print("\n📊 STEP 5: Generating visualizations...")

# 5.1: Top 20 candidates bar chart
fig, ax = plt.subplots(figsize=(14, 8))

top20_plot = effects_df.head(20)
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top20_plot)))
bars = ax.barh(range(len(top20_plot)), top20_plot['perturbation_score'], color=colors)

ax.set_yticks(range(len(top20_plot)))
ax.set_yticklabels([d[:35] + '...' if len(d) > 35 else d for d in top20_plot['drug']], fontsize=9)
ax.set_xlabel('Candidate Perturbation Score', fontsize=12)
ax.set_title('Top 20 Candidate Perturbing Drugs', fontsize=14, fontweight='bold')
ax.invert_yaxis()

# Add force magnitude as text
for i, row in enumerate(top20_plot.iterrows()):
    idx, data = row
    ax.text(data['perturbation_score'] + 0.02, i, f"F={data['force_magnitude']:.2f}", va='center', fontsize=8)

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X5_top_candidates.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X5_top_candidates.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X5_top_candidates.png'}")

# 5.2: Perturbation score distribution
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(effects_df['perturbation_score'], bins=30, color='#2E86AB', edgecolor='black', alpha=0.7)
ax.axvline(effects_df['perturbation_score'].mean(), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {effects_df["perturbation_score"].mean():.3f}')
ax.axvline(effects_df['perturbation_score'].median(), color='orange', linestyle='--', linewidth=2,
           label=f'Median: {effects_df["perturbation_score"].median():.3f}')

ax.set_xlabel('Candidate Perturbation Score')
ax.set_ylabel('Number of Drugs')
ax.set_title('Candidate Perturbation Score Distribution')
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
    c=effects_df['perturbation_score'],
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
    label='Top 10 Candidates'
)

ax.set_xlabel('Force Magnitude')
ax.set_ylabel('Mean Displacement')
ax.set_title('Force vs Displacement (Color = Perturbation Score)')
plt.colorbar(sc, ax=ax, label='Perturbation Score')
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
ax.set_title(f'Landscape Shift for Top Drug: {top_drug["drug"][:50]}...\nPerturbation Score: {top_drug["perturbation_score"]:.3f}')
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
X5 — CANDIDATE PERTURBATION ANALYSIS
VALIDATION REPORT
================================================================================

Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Drugs analyzed: {len(effects_df)}

DATA SOURCES
--------------------------------------------------------------------------------
State space: {state.shape[0]} samples
Energy: {len(energy)} samples (aligned)
Drug forces: {len(force_df)} drugs
Alignment status: {'✅ PASSED' if len(state_aligned) == len(state) else '❌ FAILED'}

PERTURBATION SCORES
--------------------------------------------------------------------------------
Score range: [{effects_df['perturbation_score'].min():.4f}, {effects_df['perturbation_score'].max():.4f}]
Score mean: {effects_df['perturbation_score'].mean():.4f}
Score std: {effects_df['perturbation_score'].std():.4f}

TOP 10 CANDIDATE PERTURBING DRUGS
--------------------------------------------------------------------------------
"""

for i, row in effects_df.head(10).iterrows():
    drug_name = row['drug'][:50] + '...' if len(row['drug']) > 50 else row['drug']
    report += f"  {i+1}. {drug_name}: score = {row['perturbation_score']:.4f}, force = {row['force_magnitude']:.4f}\n"

report += f"""
PERTURBATION MECHANISM
--------------------------------------------------------------------------------
Mean displacement range: [{effects_df['mean_displacement'].min():.4f}, {effects_df['mean_displacement'].max():.4f}]
Mean energy change range: [{effects_df['mean_energy_change'].min():.4f}, {effects_df['mean_energy_change'].max():.4f}]
S4 alignment range: [{effects_df['s4_alignment'].min():.4f}, {effects_df['s4_alignment'].max():.4f}]

TOP 25% VS BOTTOM 25% COMPARISON
--------------------------------------------------------------------------------
Top 25% mean score: {top_quarter['perturbation_score'].mean():.4f}
Bottom 25% mean score: {bottom_quarter['perturbation_score'].mean():.4f}
Difference: {top_quarter['perturbation_score'].mean() - bottom_quarter['perturbation_score'].mean():.4f}

VALIDATION STATUS
--------------------------------------------------------------------------------
[OK] State space loaded
[OK] Energy data loaded and aligned
[OK] Drug force vectors loaded
[OK] Drug-induced shifts computed (per-tumor displacement fixed)
[OK] Candidate perturbation scores computed
[OK] Top candidates identified
[OK] Visualizations generated
[OK] All outputs saved

IMPORTANT LIMITATIONS
--------------------------------------------------------------------------------
1. These are COMPUTATIONAL predictions based on cell line data
2. "Perturbation" refers to landscape movement, not biological reprogramming
3. Requires experimental validation in patient-derived models
4. Cell line responses ≠ patient responses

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
print("📊 X5 CANDIDATE PERTURBATION ANALYSIS — FINAL SUMMARY")
print("=" * 80)

print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  X5 RESULTS SUMMARY                                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Drugs Analyzed: {len(effects_df)}                                          │
│  Score Range: [{effects_df['perturbation_score'].min():.4f}, {effects_df['perturbation_score'].max():.4f}] │
│  Score Mean: {effects_df['perturbation_score'].mean():.4f}                    │
│  Score Std: {effects_df['perturbation_score'].std():.4f}                     │
│                                                                         │
│  Top 5 Candidate Perturbing Drugs:                                     │
""")

for i in range(min(5, len(effects_df))):
    row = effects_df.iloc[i]
    drug_name = row['drug'][:40] + '...' if len(row['drug']) > 40 else row['drug']
    print(f"    {i+1}. {drug_name}: {row['perturbation_score']:.4f}")

print("""
│                                                                         │
│  Key Limitations:                                                      │
│    - COMPUTATIONAL predictions only                                    │
│    - Cell line data (not patient data)                                 │
│    - Requires experimental validation                                  │
│    - "Perturbation" = landscape movement, not biology                  │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ X5 CANDIDATE PERTURBATION ANALYSIS COMPLETE!")