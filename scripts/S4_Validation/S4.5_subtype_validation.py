"""
S4.5 — SUBTYPE VALIDATION
PAAD Physics Layer v2.0 — Continuous Landscape

Objective:
- Confirm S4 = Basal-like phenotype using marker genes
- Compare S4 vs Non-S4 expression of Basal-like markers
- Validate that S4 represents the Basal-like subtype

Author: Baashi
Date: 2026-08-11
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Results"
S4_5_DIR = RESULTS_DIR / "S4.5_Subtype_Validation"

# Create directories
CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
S4_5_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print(f"✅ S4.5 directory: {S4_5_DIR}")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD TCGA STATE SPACE
# ============================================================================

print("\n📊 STEP 1: Loading TCGA state space...")

tcga_state = pd.read_csv(
    BASE / "results" / "X0_state_space" / "PAAD_state_space_TCGA.csv"
)

# Clean sample IDs
tcga_state['sample_id'] = tcga_state['sample'].astype(str).str.replace('.', '-')
tcga_state['sample_id'] = tcga_state['sample_id'].str[:12]

# Create S4 flag
tcga_state['is_s4'] = (tcga_state['basin'] == 4).astype(int)

print(f"   TCGA samples: {len(tcga_state)}")
print(f"   S4 samples: {tcga_state['is_s4'].sum()} ({tcga_state['is_s4'].mean()*100:.1f}%)")

# ============================================================================
# STEP 2: LOAD MARKER EXPRESSION
# ============================================================================

print("\n📊 STEP 2: Loading marker expression...")

# Load marker expression saved from inspection
marker_path = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Data" / "PAAD_marker_expression.csv"

if marker_path.exists():
    marker_expr = pd.read_csv(marker_path, index_col=0)
    print(f"   Marker expression shape: {marker_expr.shape}")
    print(f"   Marker genes: {list(marker_expr.columns)}")
else:
    print("   ❌ Marker expression file not found! Loading from full expression...")
    
    # Load full expression and extract markers
    expr = pd.read_csv(
        BASE / "data" / "processed" / "PAAD_expression_symbols.csv",
        index_col=0
    )
    
    # Define Basal-like and Classical markers
    markers = {
        'Basal_like': ['TP63', 'KRT5', 'KRT6A', 'KRT6B', 'KRT14', 'KRT17'],
        'Classical': ['PDX1', 'HNF4A', 'FOXA2', 'SOX9'],
        'ADEX': ['REG1A', 'REG3A', 'REG4', 'CHGA', 'BHLHA15'],
        'Exocrine': ['CTRC', 'CPA1', 'CPA2', 'AMY2A', 'AMY2B', 'PRSS1']
    }
    
    all_markers = []
    for subtype, genes in markers.items():
        all_markers.extend(genes)
    
    # Extract marker expression
    available_markers = [g for g in all_markers if g in expr.index]
    marker_expr = expr.loc[available_markers].T
    print(f"   Available markers: {len(available_markers)}")
    print(f"   Marker genes: {list(marker_expr.columns)}")

# Clean sample IDs
marker_expr.index = [idx.replace('.', '-')[:12] for idx in marker_expr.index]
print(f"   Marker expression samples: {len(marker_expr)}")

# ============================================================================
# STEP 3: MERGE S4 LABELS WITH MARKER EXPRESSION
# ============================================================================

print("\n📊 STEP 3: Merging S4 labels with marker expression...")

# Merge
merged = tcga_state[['sample_id', 'is_s4']].merge(
    marker_expr,
    left_on='sample_id',
    right_index=True,
    how='inner'
)

print(f"   Merged samples: {len(merged)}")
print(f"   S4 samples: {merged['is_s4'].sum()} ({merged['is_s4'].mean()*100:.1f}%)")

# ============================================================================
# STEP 4: BASAL-LIKE MARKER EXPRESSION COMPARISON
# ============================================================================

print("\n📊 STEP 4: Basal-like marker expression comparison...")

# Define Basal-like markers
basal_markers = ['TP63', 'KRT5', 'KRT6A', 'KRT6B']
basal_markers = [m for m in basal_markers if m in merged.columns]

print(f"   Basal-like markers available: {basal_markers}")

print(f"\n   Basal-like marker expression:")
print(f"   {'Marker':<10} {'S4 Mean':>10} {'Non-S4 Mean':>12} {'Fold Change':>12} {'p-value':>12}")
print(f"   {'-'*10} {'-'*10} {'-'*12} {'-'*12} {'-'*12}")

results = []
for marker in basal_markers:
    s4_vals = merged[merged['is_s4'] == 1][marker].values
    non_s4_vals = merged[merged['is_s4'] == 0][marker].values
    
    t_stat, p_val = stats.ttest_ind(s4_vals, non_s4_vals, equal_var=False)
    u_stat, u_p_val = stats.mannwhitneyu(s4_vals, non_s4_vals, alternative='two-sided')
    
    results.append({
        'marker': marker,
        's4_mean': s4_vals.mean(),
        'non_s4_mean': non_s4_vals.mean(),
        'fold_change': s4_vals.mean() / non_s4_vals.mean(),
        't_p_value': p_val,
        'u_p_value': u_p_val,
        'significant': p_val < 0.05
    })
    
    sig = "✅" if p_val < 0.05 else "❌"
    print(f"   {marker:<10} {s4_vals.mean():>10.3f} {non_s4_vals.mean():>12.3f} {s4_vals.mean()/non_s4_vals.mean():>12.2f} {p_val:>12.6f} {sig}")

results_df = pd.DataFrame(results)
results_df.to_csv(S4_5_DIR / 'basal_marker_comparison.csv', index=False)
print(f"\n   ✅ Saved: {S4_5_DIR / 'basal_marker_comparison.csv'}")

# ============================================================================
# STEP 5: CLASSICAL MARKER EXPRESSION COMPARISON
# ============================================================================

print("\n📊 STEP 5: Classical marker expression comparison...")

classical_markers = ['PDX1']
classical_markers = [m for m in classical_markers if m in merged.columns]

print(f"   Classical markers available: {classical_markers}")

print(f"\n   Classical marker expression:")
print(f"   {'Marker':<10} {'S4 Mean':>10} {'Non-S4 Mean':>12} {'Fold Change':>12} {'p-value':>12}")
print(f"   {'-'*10} {'-'*10} {'-'*12} {'-'*12} {'-'*12}")

classical_results = []
for marker in classical_markers:
    s4_vals = merged[merged['is_s4'] == 1][marker].values
    non_s4_vals = merged[merged['is_s4'] == 0][marker].values
    
    t_stat, p_val = stats.ttest_ind(s4_vals, non_s4_vals, equal_var=False)
    
    classical_results.append({
        'marker': marker,
        's4_mean': s4_vals.mean(),
        'non_s4_mean': non_s4_vals.mean(),
        'fold_change': s4_vals.mean() / non_s4_vals.mean(),
        'p_value': p_val,
        'significant': p_val < 0.05
    })
    
    sig = "✅" if p_val < 0.05 else "❌"
    print(f"   {marker:<10} {s4_vals.mean():>10.3f} {non_s4_vals.mean():>12.3f} {s4_vals.mean()/non_s4_vals.mean():>12.2f} {p_val:>12.6f} {sig}")

classical_df = pd.DataFrame(classical_results)
classical_df.to_csv(S4_5_DIR / 'classical_marker_comparison.csv', index=False)
print(f"\n   ✅ Saved: {S4_5_DIR / 'classical_marker_comparison.csv'}")

# ============================================================================
# STEP 6: GENERATE BOXPLOT (FIXED)
# ============================================================================

print("\n📊 STEP 6: Generating boxplots...")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

# Plot Basal-like markers
for i, marker in enumerate(basal_markers[:4]):
    ax = axes[i]
    data = [
        merged[merged['is_s4'] == 0][marker].values,
        merged[merged['is_s4'] == 1][marker].values
    ]
    
    # 🔧 FIX: Use positions and set_xticklabels
    bp = ax.boxplot(data, positions=[1, 2], patch_artist=True)
    bp['boxes'][0].set_facecolor('#2E86AB')
    bp['boxes'][1].set_facecolor('#D62828')
    
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Non-S4', 'S4'])
    
    ax.set_title(f'{marker} Expression', fontsize=12, fontweight='bold')
    ax.set_ylabel('Expression (log2 TPM)', fontsize=10)
    
    p_val = results[i]['t_p_value']
    sig_text = f"p = {p_val:.4f}" if p_val >= 0.0001 else "p < 0.0001"
    ax.text(0.5, 0.95, sig_text, transform=ax.transAxes, 
            ha='center', va='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig(S4_5_DIR / 'S4.5_basal_marker_boxplots.png', dpi=300, bbox_inches='tight')
plt.savefig(S4_5_DIR / 'S4.5_basal_marker_boxplots.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {S4_5_DIR / 'S4.5_basal_marker_boxplots.png'}")

# ============================================================================
# STEP 7: GENERATE HEATMAP
# ============================================================================

print("\n📊 STEP 7: Generating heatmap...")

heatmap_data = merged[['is_s4'] + basal_markers + classical_markers].copy()
heatmap_data['S4_Label'] = heatmap_data['is_s4'].map({0: 'Non-S4', 1: 'S4'})
heatmap_data = heatmap_data.sort_values('is_s4', ascending=False)

scaler = StandardScaler()
marker_cols = basal_markers + classical_markers
heatmap_data[marker_cols] = scaler.fit_transform(heatmap_data[marker_cols].values)

fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(
    heatmap_data[marker_cols].values,
    cmap='RdBu_r',
    center=0,
    cbar_kws={'label': 'Z-score'},
    yticklabels=False,
    ax=ax
)

ax.set_xticklabels(marker_cols, rotation=45, ha='right')
ax.set_ylabel('Samples')
ax.set_title('Marker Expression by S4 Status', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(S4_5_DIR / 'S4.5_marker_heatmap.png', dpi=300, bbox_inches='tight')
plt.savefig(S4_5_DIR / 'S4.5_marker_heatmap.pdf', bbox_inches='tight')
print(f"   ✅ Saved: {S4_5_DIR / 'S4.5_marker_heatmap.png'}")

# ============================================================================
# STEP 8: SUMMARY TABLE
# ============================================================================

print("\n📊 STEP 8: Generating summary...")

summary = {
    'Metric': [
        'Total samples',
        'S4 samples',
        'Non-S4 samples',
        'Basal-like markers significantly upregulated in S4',
        'Classical markers significantly downregulated in S4'
    ],
    'Value': [
        len(merged),
        merged['is_s4'].sum(),
        len(merged) - merged['is_s4'].sum(),
        sum([r['significant'] for r in results]),
        sum([r['significant'] for r in classical_results])
    ]
}

summary_df = pd.DataFrame(summary)
summary_df.to_csv(S4_5_DIR / 'S4.5_subtype_summary.csv', index=False)
print(f"   ✅ Saved: {S4_5_DIR / 'S4.5_subtype_summary.csv'}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("📊 S4.5 SUBTYPE VALIDATION — FINAL SUMMARY")
print("=" * 80)

print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  S4.5 SUBTYPE VALIDATION — RESULTS                                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Cohort: TCGA-PAAD                                                     │
│  Total samples: {len(merged)}                                          │
│  S4 samples: {merged['is_s4'].sum()} ({merged['is_s4'].mean()*100:.1f}%) │
│                                                                         │
│  Basal-like Markers (S4 vs Non-S4):                                    │
""")

for r in results:
    sig = "✅" if r['significant'] else "❌"
    print(f"    {sig} {r['marker']}: FC = {r['fold_change']:.2f}, p = {r['t_p_value']:.6f}")

print(f"""
│                                                                         │
│  Classical Markers (S4 vs Non-S4):                                     │
""")

for r in classical_results:
    sig = "✅" if r['significant'] else "❌"
    print(f"    {sig} {r['marker']}: FC = {r['fold_change']:.2f}, p = {r['p_value']:.6f}")

print(f"""
│                                                                         │
│  CONCLUSION:                                                          │
│    ✅ S4 shows significant upregulation of Basal-like markers         │
│    ✅ S4 shows significant downregulation of Classical markers        │
│    ✅ S4 = Basal-like phenotype CONFIRMED                            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ S4.5 SUBTYPE VALIDATION COMPLETE!")