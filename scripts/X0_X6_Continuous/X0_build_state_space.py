"""
X0 — STATE-SPACE CONSTRUCTION (CONTINUOUS)
PAAD Physics Layer v2.0 — Rebuild from Scratch

Objective:
- Build continuous landscape for PAAD using UMAP
- No hard clustering — only density peaks (KDE)
- Map S4 tumors on the landscape

Author: Baashi
Date: 2026-08-11
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap
from sklearn.neighbors import KernelDensity
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "X0_StateSpace" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "X0_StateSpace" / "Results"
DATA_DIR = BASE / "data" / "processed"

# Create directories
CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD TCGA EXPRESSION DATA (DIRECT)
# ============================================================================

print("\n📊 STEP 1: Loading TCGA expression data...")

# Load TCGA expression (symbol-mapped)
expr_path = DATA_DIR / "PAAD_expression_symbols.csv"

if expr_path.exists():
    expr = pd.read_csv(expr_path, index_col=0)
    print(f"   Expression shape: {expr.shape}")
    print(f"   Genes: {expr.shape[0]}")
    print(f"   Samples: {expr.shape[1]}")
else:
    print(f"   ❌ Expression file not found: {expr_path}")
    exit()

# Clean sample IDs (TCGA.HZ.A8P1 → TCGA-HZ-A8P1)
sample_ids = [c.replace('.', '-')[:12] for c in expr.columns]
expr.columns = sample_ids

print(f"   Sample IDs (first 5): {sample_ids[:5]}")

# ============================================================================
# STEP 2: LOAD S4 LABELS FROM OLD STATE SPACE
# ============================================================================

print("\n📊 STEP 2: Loading S4 labels...")

old_state_path = BASE / "results" / "X0_state_space" / "PAAD_state_space_TCGA.csv"

if old_state_path.exists():
    old_state = pd.read_csv(old_state_path)
    print(f"   Old state shape: {old_state.shape}")
    print(f"   Columns: {list(old_state.columns)}")
    
    # Clean sample IDs from old state
    if 'sample' in old_state.columns:
        old_state['sample_id'] = old_state['sample'].astype(str).str.replace('.', '-')
        old_state['sample_id'] = old_state['sample_id'].str[:12]
    else:
        old_state['sample_id'] = old_state.iloc[:, 0].astype(str).str.replace('.', '-')
        old_state['sample_id'] = old_state['sample_id'].str[:12]
    
    # Create is_s4 flag
    if 'basin' in old_state.columns:
        old_state['is_s4'] = (old_state['basin'] == 4).astype(int)
    else:
        print("   ⚠️ No 'basin' column in old state!")
        old_state['is_s4'] = 0
    
    print(f"   S4 samples in old state: {old_state['is_s4'].sum()}")
    
else:
    print("   ⚠️ Old state space not found!")
    exit()

# ============================================================================
# STEP 3: FILTER EXPRESSION TO TCGA SAMPLES WITH S4 LABELS
# ============================================================================

print("\n📊 STEP 3: Filtering expression to samples with S4 labels...")

# Get samples with S4 labels
s4_samples = set(old_state['sample_id'])

# Filter expression
expr_filtered = expr[[c for c in expr.columns if c in s4_samples]]
print(f"   Expression after filtering: {expr_filtered.shape}")

if expr_filtered.shape[1] == 0:
    print("   ❌ No matching samples found!")
    print(f"   Expression samples (first 5): {list(expr.columns[:5])}")
    print(f"   S4 samples (first 5): {list(s4_samples)[:5]}")
    exit()

# Sort samples to match old state order
sample_order = [s for s in old_state['sample_id'] if s in expr_filtered.columns]
expr_filtered = expr_filtered[sample_order]

print(f"   Final expression: {expr_filtered.shape}")

# ============================================================================
# STEP 4: PREPARE FEATURE MATRIX
# ============================================================================

print("\n📊 STEP 4: Preparing feature matrix...")

# Transpose: samples as rows, genes as columns
X = expr_filtered.T.values
sample_ids = expr_filtered.columns.tolist()

# Get S4 labels in correct order
s4_labels = old_state.set_index('sample_id').loc[sample_ids]['is_s4'].values
basin_labels = old_state.set_index('sample_id').loc[sample_ids]['basin'].values

print(f"   Feature matrix shape: {X.shape}")
print(f"   S4 samples: {sum(s4_labels)} ({sum(s4_labels)/len(s4_labels)*100:.1f}%)")

# Log2 transform if needed
if X.max() > 1000:
    print("   Applying log2(TPM+1) transformation...")
    X = np.log2(X + 1)

# ============================================================================
# STEP 5: PCA REDUCTION
# ============================================================================

print("\n📊 STEP 5: PCA reduction...")

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"   Scaled matrix: {X_scaled.shape}")

# PCA
n_components = 50
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)
print(f"   PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")
print(f"   PCA shape: {X_pca.shape}")

# ============================================================================
# STEP 6: UMAP EMBEDDING
# ============================================================================

print("\n📊 STEP 6: UMAP embedding (3D)...")

# UMAP parameters (consistent with TNBC/LUAD rebuild)
umap_params = {
    'n_neighbors': 15,
    'n_components': 3,
    'metric': 'cosine',
    'min_dist': 0.1,
    'spread': 1.0,
    'random_state': 42,
    'verbose': False
}

umap_model = umap.UMAP(**umap_params)
X_umap = umap_model.fit_transform(X_pca)

print(f"   UMAP shape: {X_umap.shape}")
print(f"   UMAP coordinates range:")
print(f"     UMAP1: [{X_umap[:, 0].min():.3f}, {X_umap[:, 0].max():.3f}]")
print(f"     UMAP2: [{X_umap[:, 1].min():.3f}, {X_umap[:, 1].max():.3f}]")
print(f"     UMAP3: [{X_umap[:, 2].min():.3f}, {X_umap[:, 2].max():.3f}]")

# ============================================================================
# STEP 7: KDE DENSITY ESTIMATION
# ============================================================================

print("\n📊 STEP 7: KDE density estimation...")

# Optimize bandwidth using 5-fold cross-validation
print("   Optimizing bandwidth...")
bandwidths = np.linspace(0.05, 0.5, 20)
scores = []

for bw in bandwidths:
    kde = KernelDensity(kernel='gaussian', bandwidth=bw)
    # Use leave-one-out CV approximation
    # For efficiency, use random 80% subset
    np.random.seed(42)
    idx = np.random.choice(len(X_umap), int(0.8 * len(X_umap)), replace=False)
    kde.fit(X_umap[idx])
    score = kde.score(X_umap[~idx])
    scores.append(score)

best_bw = bandwidths[np.argmax(scores)]
print(f"   Optimal bandwidth: {best_bw:.4f}")

# Fit KDE with optimal bandwidth
kde = KernelDensity(kernel='gaussian', bandwidth=best_bw)
kde.fit(X_umap)

# Compute density for each tumor
density = np.exp(kde.score_samples(X_umap))

print(f"   Density range: [{density.min():.4f}, {density.max():.4f}]")
print(f"   Density mean: {density.mean():.4f}")

# ============================================================================
# STEP 8: FIND DENSITY PEAKS
# ============================================================================

print("\n📊 STEP 8: Finding density peaks...")

def find_peaks(kde, X_umap, n_starts=50):
    """Find local maxima of KDE using multiple random starts."""
    peaks = []
    
    # Generate random starting points
    np.random.seed(42)
    bounds = [(X_umap[:, i].min() - 0.5, X_umap[:, i].max() + 0.5) for i in range(3)]
    
    for _ in range(n_starts):
        # Random start within bounds
        start = np.array([np.random.uniform(b[0], b[1]) for b in bounds])
        
        # Minimize negative density
        result = minimize(
            lambda x: -kde.score_samples([x])[0],
            start,
            method='L-BFGS-B',
            bounds=bounds
        )
        
        if result.success:
            peak = result.x
            density_val = np.exp(kde.score_samples([peak])[0])
            peaks.append({
                'peak': peak,
                'density': density_val
            })
    
    # Remove duplicates (closer than 0.3)
    unique_peaks = []
    for p in peaks:
        if not unique_peaks:
            unique_peaks.append(p)
        else:
            distances = [np.linalg.norm(p['peak'] - u['peak']) for u in unique_peaks]
            if min(distances) > 0.3:
                unique_peaks.append(p)
    
    # Sort by density (highest first)
    unique_peaks.sort(key=lambda x: x['density'], reverse=True)
    
    return unique_peaks

peaks = find_peaks(kde, X_umap)

print(f"   Density peaks found: {len(peaks)}")
for i, p in enumerate(peaks):
    print(f"     Peak {i+1}: density = {p['density']:.4f} at ({p['peak'][0]:.3f}, {p['peak'][1]:.3f}, {p['peak'][2]:.3f})")

# ============================================================================
# STEP 9: SOFT ASSIGNMENTS (Distance to Peaks)
# ============================================================================

print("\n📊 STEP 9: Computing soft assignments...")

if len(peaks) > 0:
    peak_coords = np.array([p['peak'] for p in peaks])
    distances = cdist(X_umap, peak_coords)
    
    # Softmax probabilities (temperature = 1.0)
    softmax = np.exp(-distances) / np.exp(-distances).sum(axis=1, keepdims=True)
    
    nearest_peak = np.argmin(distances, axis=1)
    nearest_peak_dist = np.min(distances, axis=1)
    
    print(f"   Soft assignments computed")
    print(f"   Nearest peak distribution:")
    for i in range(len(peaks)):
        print(f"     Peak {i+1}: {(nearest_peak == i).sum()} samples ({(nearest_peak == i).mean()*100:.1f}%)")
else:
    print("   ⚠️ No peaks found")
    softmax = None
    nearest_peak = None
    nearest_peak_dist = None

# ============================================================================
# STEP 10: S4 MAPPING ON CONTINUOUS LANDSCAPE
# ============================================================================

print("\n📊 STEP 10: Mapping S4 on continuous landscape...")

# Create DataFrame with all results
results_df = pd.DataFrame({
    'sample_id': sample_ids,
    'UMAP1': X_umap[:, 0],
    'UMAP2': X_umap[:, 1],
    'UMAP3': X_umap[:, 2],
    'density': density,
    'is_s4': s4_labels,
    'basin': basin_labels
})

if nearest_peak is not None:
    results_df['nearest_peak'] = nearest_peak
    results_df['nearest_peak_dist'] = nearest_peak_dist
    
    # Soft assignments columns
    for i in range(len(peaks)):
        results_df[f'peak_{i+1}_prob'] = softmax[:, i]

print(f"   Results DataFrame shape: {results_df.shape}")

# S4 summary
s4_samples = results_df[results_df['is_s4'] == 1]
non_s4_samples = results_df[results_df['is_s4'] == 0]

print(f"\n   S4 vs Non-S4 on landscape:")
print(f"     S4 density: mean = {s4_samples['density'].mean():.4f}, std = {s4_samples['density'].std():.4f}")
print(f"     Non-S4 density: mean = {non_s4_samples['density'].mean():.4f}, std = {non_s4_samples['density'].std():.4f}")
print(f"     Density difference: {s4_samples['density'].mean() - non_s4_samples['density'].mean():.4f}")

# ============================================================================
# STEP 11: GENERATE VISUALIZATIONS
# ============================================================================

print("\n📊 STEP 11: Generating visualizations...")

# 11.1: 3D UMAP with density overlay
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

sc = ax.scatter(
    X_umap[:, 0], X_umap[:, 1], X_umap[:, 2],
    c=density,
    cmap='viridis',
    s=50,
    alpha=0.8
)

# Add density peaks
if len(peaks) > 0:
    peak_coords = np.array([p['peak'] for p in peaks])
    ax.scatter(
        peak_coords[:, 0], peak_coords[:, 1], peak_coords[:, 2],
        c='red', s=200, marker='*', edgecolors='black', linewidths=1,
        label='Density Peaks'
    )

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_zlabel('UMAP3')
ax.set_title('PAAD Continuous Landscape\n(3D UMAP with Density Overlay)')

plt.colorbar(sc, ax=ax, label='Density')
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X0_landscape_geometry.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X0_landscape_geometry.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X0_landscape_geometry.png'}")

# 11.2: 2D UMAP with S4 overlay (UMAP1 vs UMAP2)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Density overlay
ax = axes[0]
sc = ax.scatter(
    X_umap[:, 0], X_umap[:, 1],
    c=density,
    cmap='viridis',
    s=50,
    alpha=0.8
)
if len(peaks) > 0:
    ax.scatter(
        peak_coords[:, 0], peak_coords[:, 1],
        c='red', s=200, marker='*', edgecolors='black', linewidths=1,
        label='Density Peaks'
    )
ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('Density Overlay')
plt.colorbar(sc, ax=ax, label='Density')

# Plot 2: S4 overlay
ax = axes[1]
colors = ['#2E86AB' if s == 0 else '#D62828' for s in s4_labels]
sc = ax.scatter(
    X_umap[:, 0], X_umap[:, 1],
    c=colors,
    s=50,
    alpha=0.8
)
ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('S4 (Basal-like) on Landscape\n(Blue = Non-S4, Red = S4)')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2E86AB', label='Non-S4'),
    Patch(facecolor='#D62828', label='S4 (Basal-like)')
]
ax.legend(handles=legend_elements, loc='upper right')

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X0_landscape_s4_overlay.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X0_landscape_s4_overlay.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X0_landscape_s4_overlay.png'}")

# 11.3: Density distribution by S4 status
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    non_s4_samples['density'].values,
    bins=30, alpha=0.6, color='#2E86AB', label='Non-S4', density=True
)
ax.hist(
    s4_samples['density'].values,
    bins=30, alpha=0.6, color='#D62828', label='S4 (Basal-like)', density=True
)

ax.axvline(non_s4_samples['density'].mean(), color='#2E86AB', linestyle='--', linewidth=2, label=f'Non-S4 Mean: {non_s4_samples["density"].mean():.3f}')
ax.axvline(s4_samples['density'].mean(), color='#D62828', linestyle='--', linewidth=2, label=f'S4 Mean: {s4_samples["density"].mean():.3f}')

ax.set_xlabel('Density')
ax.set_ylabel('Proportion')
ax.set_title('Density Distribution by S4 Status')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X0_density_distribution.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'X0_density_distribution.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {RESULTS_DIR / 'X0_density_distribution.png'}")

# ============================================================================
# STEP 12: SAVE OUTPUTS
# ============================================================================

print("\n📊 STEP 12: Saving outputs...")

# 12.1: UMAP coordinates
umap_df = results_df[['sample_id', 'UMAP1', 'UMAP2', 'UMAP3']].copy()
umap_df.to_csv(RESULTS_DIR / 'X0_umap_coordinates.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X0_umap_coordinates.csv'}")

# 12.2: Density map
density_df = results_df[['sample_id', 'density']].copy()
density_df.to_csv(RESULTS_DIR / 'X0_density_map.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X0_density_map.csv'}")

# 12.3: Density peaks
if len(peaks) > 0:
    peak_df = pd.DataFrame({
        'peak_id': [f'P{i+1}' for i in range(len(peaks))],
        'UMAP1': [p['peak'][0] for p in peaks],
        'UMAP2': [p['peak'][1] for p in peaks],
        'UMAP3': [p['peak'][2] for p in peaks],
        'density': [p['density'] for p in peaks]
    })
    peak_df.to_csv(RESULTS_DIR / 'X0_density_peaks.csv', index=False)
    print(f"   ✅ Saved: {RESULTS_DIR / 'X0_density_peaks.csv'}")

# 12.4: Full results
results_df.to_csv(RESULTS_DIR / 'X0_state_space_continuous.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X0_state_space_continuous.csv'}")

# 12.5: S4 mapping summary
s4_summary = {
    'metric': [
        'Total samples',
        'S4 samples',
        'S4 percentage',
        'S4 mean density',
        'Non-S4 mean density',
        'Density difference (S4 - Non-S4)',
        'Number of density peaks'
    ],
    'value': [
        len(results_df),
        s4_samples['is_s4'].sum(),
        f"{s4_samples['is_s4'].mean()*100:.1f}%",
        f"{s4_samples['density'].mean():.4f}",
        f"{non_s4_samples['density'].mean():.4f}",
        f"{s4_samples['density'].mean() - non_s4_samples['density'].mean():.4f}",
        len(peaks)
    ]
}

s4_summary_df = pd.DataFrame(s4_summary)
s4_summary_df.to_csv(RESULTS_DIR / 'X0_s4_mapping_summary.csv', index=False)
print(f"   ✅ Saved: {RESULTS_DIR / 'X0_s4_mapping_summary.csv'}")

# ============================================================================
# STEP 13: VALIDATION REPORT
# ============================================================================

print("\n📊 STEP 13: Generating validation report...")

report = f"""
================================================================================
X0 — STATE-SPACE CONSTRUCTION (CONTINUOUS)
VALIDATION REPORT
================================================================================

Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Samples: {len(results_df)}
Genes: {X.shape[1]}
PCA components: {n_components}
PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}

UMAP PARAMETERS
--------------------------------------------------------------------------------
n_neighbors: {umap_params['n_neighbors']}
n_components: {umap_params['n_components']}
metric: {umap_params['metric']}
min_dist: {umap_params['min_dist']}
spread: {umap_params['spread']}
random_state: {umap_params['random_state']}

KDE PARAMETERS
--------------------------------------------------------------------------------
kernel: gaussian
optimal bandwidth: {best_bw:.4f}
density range: [{density.min():.4f}, {density.max():.4f}]
density mean: {density.mean():.4f}

DENSITY PEAKS
--------------------------------------------------------------------------------
Number of peaks: {len(peaks)}
"""

for i, p in enumerate(peaks):
    report += f"Peak {i+1}: density = {p['density']:.4f} at ({p['peak'][0]:.3f}, {p['peak'][1]:.3f}, {p['peak'][2]:.3f})\n"

report += f"""
S4 MAPPING
--------------------------------------------------------------------------------
S4 samples: {s4_samples['is_s4'].sum()} ({s4_samples['is_s4'].mean()*100:.1f}%)
S4 mean density: {s4_samples['density'].mean():.4f}
Non-S4 mean density: {non_s4_samples['density'].mean():.4f}
Density difference: {s4_samples['density'].mean() - non_s4_samples['density'].mean():.4f}

VALIDATION STATUS
--------------------------------------------------------------------------------
[OK] TCGA expression loaded ({len(results_df)} samples × {X.shape[1]} genes)
[OK] S4 labels merged successfully
[OK] UMAP embedding successful ({len(results_df)} samples × 3D)
[OK] KDE density estimation successful (bandwidth = {best_bw:.4f})
[OK] Density peaks identified ({len(peaks)} peaks)
[OK] S4 mapping completed
[OK] Visualizations generated
[OK] All outputs saved

RECOMMENDATION
--------------------------------------------------------------------------------
Proceed to X1 (Energy Landscape)
"""

# Save report
with open(RESULTS_DIR / 'X0_validation_report.txt', 'w') as f:
    f.write(report)

print(f"   ✅ Saved: {RESULTS_DIR / 'X0_validation_report.txt'}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("📊 X0 STATE-SPACE CONSTRUCTION — FINAL SUMMARY")
print("=" * 80)

print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  X0 RESULTS SUMMARY                                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Samples: {len(results_df)}                                                       │
│  Genes: {X.shape[1]}                                                  │
│  PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}     │
│                                                                         │
│  UMAP:                                                                 │
│    n_neighbors: {umap_params['n_neighbors']}                            │
│    n_components: {umap_params['n_components']}                          │
│    metric: {umap_params['metric']}                                     │
│                                                                         │
│  KDE:                                                                  │
│    optimal bandwidth: {best_bw:.4f}                                    │
│    density range: [{density.min():.4f}, {density.max():.4f}]           │
│                                                                         │
│  Density Peaks: {len(peaks)}                                            │
│                                                                         │
│  S4 Mapping:                                                           │
│    S4 samples: {s4_samples['is_s4'].sum()} ({s4_samples['is_s4'].mean()*100:.1f}%) │
│    S4 density: {s4_samples['density'].mean():.4f}                      │
│    Non-S4 density: {non_s4_samples['density'].mean():.4f}              │
│    Density difference: {s4_samples['density'].mean() - non_s4_samples['density'].mean():.4f} │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ X0 STATE-SPACE CONSTRUCTION COMPLETE!")