"""
X3 — DRUG PERTURBATION ANALYSIS (REBUILD — REAL DATA)
PAAD Physics Layer v2.0 — Rebuild from Scratch

Objective:
- Use REAL CCLE expression + PRISM drug data
- Compute REAL drug-axis correlations
- Project drugs onto continuous landscape
- Rank drugs by perturbation magnitude

Author: Baashi
Date: 2026-08-13
Version: v2.0 (Fixed)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "X3_DrugForces" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "X3_DrugForces" / "Results"
X0_DIR = BASE / "Rebuild_PAAD_Continuous" / "X0_StateSpace" / "Results"
DATA_DIR = BASE / "data" / "raw"

CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("X3 — DRUG PERTURBATION ANALYSIS")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD TCGA LANDSCAPE (WITH VALIDATION)
# ============================================================================

print("\n📊 STEP 1: Loading TCGA landscape...")

state_space = pd.read_csv(X0_DIR / 'X0_state_space_continuous.csv')
print(f"   State space samples: {len(state_space)}")
print(f"   S4 samples: {state_space['is_s4'].sum()} ({state_space['is_s4'].mean()*100:.1f}%)")

landscape = state_space[['sample_id', 'UMAP1', 'UMAP2', 'UMAP3', 'is_s4']].copy()
print(f"   Landscape shape: {landscape.shape}")

# ============================================================================
# STEP 2: LOAD CCLE SAMPLE INFO
# ============================================================================

print("\n📊 STEP 2: Loading CCLE sample info...")

ccle_info_path = DATA_DIR / "CCLE" / "CCLE_sample_info.csv"

if not ccle_info_path.exists():
    print(f"   ❌ CCLE_sample_info.csv not found at: {ccle_info_path}")
    print("   Please check the file path.")
    exit()

ccle_info = pd.read_csv(ccle_info_path)
print(f"   CCLE sample info shape: {ccle_info.shape}")

# Filter to PDAC cell lines
pdac_cells = ccle_info[ccle_info['OncotreePrimaryDisease'].str.contains('Pancreatic|pancreatic|PAAD', na=False)]
print(f"   PDAC cell lines: {len(pdac_cells)}")

if len(pdac_cells) == 0:
    print("   ⚠️ No PDAC cell lines found! Trying alternative filtering...")
    pdac_cells = ccle_info[ccle_info['CellLineName'].str.contains('PAAD|PANC', na=False)]
    print(f"   PDAC cell lines (alt): {len(pdac_cells)}")

pdac_ids = pdac_cells['ModelID'].values if len(pdac_cells) > 0 else []
print(f"   PDAC ModelIDs: {len(pdac_ids)}")

# Create mapping
model_to_name = {}
for _, row in pdac_cells.iterrows():
    model_id = row['ModelID']
    cell_name = row.get('StrippedCellLineName', str(row.get('CellLineName', ''))).upper().replace(' ', '').replace('-', '').replace('_', '')
    model_to_name[model_id] = cell_name

print(f"   Model to name mapping: {len(model_to_name)} entries")

# ============================================================================
# STEP 3: LOAD CCLE EXPRESSION
# ============================================================================

print("\n📊 STEP 3: Loading CCLE expression...")

ccle_expr_path = DATA_DIR / "CCLE" / "CCLE_expression.csv"

if not ccle_expr_path.exists():
    print("   ❌ CCLE_expression.csv not found!")
    exit()

ccle_expr = pd.read_csv(ccle_expr_path)
print(f"   CCLE expression shape: {ccle_expr.shape}")

# Get expression columns
expr_cols = [c for c in ccle_expr.columns if '(' in str(c) and ')' in str(c)]
print(f"   Expression columns: {len(expr_cols)}")

# Create expression matrix
expr_data = ccle_expr[expr_cols].values.T
expr_df = pd.DataFrame(expr_data, index=expr_cols, columns=ccle_expr['ModelID'].values)

# Remove duplicate columns
expr_df = expr_df.loc[:, ~expr_df.columns.duplicated(keep='first')]
print(f"   Expression matrix: {expr_df.shape}")

# Filter to PDAC cell lines
pdac_expr_cols = [c for c in expr_df.columns if c in pdac_ids]
if len(pdac_expr_cols) > 0:
    ccle_pdac = expr_df[pdac_expr_cols]
    print(f"   PDAC expression: {ccle_pdac.shape[0]} genes × {ccle_pdac.shape[1]} cell lines")
else:
    print("   ❌ No PDAC cell lines found in expression!")
    exit()

# ============================================================================
# STEP 4: LOAD PRISM DRUG RESPONSE
# ============================================================================

print("\n📊 STEP 4: Loading PRISM drug response...")

prism_path = DATA_DIR / "PRISM" / "PRISM_cleaned.csv"

if not prism_path.exists():
    print(f"   ❌ PRISM_cleaned.csv not found at: {prism_path}")
    print("   Please check the file path.")
    exit()

prism = pd.read_csv(prism_path, index_col=0)
print(f"   PRISM shape: {prism.shape[0]} drugs × {prism.shape[1]} cell lines")
print(f"   PRISM columns (first 5): {list(prism.columns[:5])}")

# Filter PRISM to PDAC cell lines
pdac_prism_cols = []
for p_id in pdac_ids:
    for col in prism.columns:
        col_str = str(col)
        if p_id == col_str or p_id in col_str:
            pdac_prism_cols.append(col)

pdac_prism_cols = list(set(pdac_prism_cols))

if len(pdac_prism_cols) > 0:
    prism_pdac = prism[pdac_prism_cols]
    print(f"   PRISM PDAC: {prism_pdac.shape[0]} drugs × {prism_pdac.shape[1]} cell lines")
else:
    print("   ❌ No PDAC cell lines found in PRISM!")
    exit()

# ============================================================================
# STEP 5: COMPUTE DRUG-AXIS CORRELATIONS (WITH ALIGNMENT VALIDATION)
# ============================================================================

print("\n📊 STEP 5: Computing drug-axis correlations...")

# Extract gene symbols from CCLE index
ccle_gene_symbols = {}
for gene in ccle_pdac.index:
    if '(' in gene and ')' in gene:
        symbol = gene.split('(')[0].strip()
        ccle_gene_symbols[symbol] = gene

print(f"   Extracted {len(ccle_gene_symbols)} gene symbols from CCLE")

# Define biological axes
axis_genes = {
    'Proliferation': ['MKI67', 'TOP2A', 'CCNB1', 'PCNA', 'E2F1'],
    'EMT': ['VIM', 'CDH2', 'SNAI1', 'ZEB1', 'TWIST1', 'FN1'],
    'Immune': ['CD8A', 'CD8B', 'CD4', 'FOXP3', 'PDCD1', 'CTLA4', 'LAG3'],
    'Hypoxia': ['HIF1A', 'VEGFA', 'SLC2A1', 'PDK1', 'LDHA'],
    'DNA_Repair': ['BRCA1', 'BRCA2', 'RAD51', 'ATM', 'ATR', 'CHEK1', 'CHEK2'],
    'PI3K_AKT': ['PIK3CA', 'AKT1', 'MTOR', 'PTEN', 'TSC1', 'TSC2'],
    'KRAS': ['KRAS', 'HRAS', 'NRAS', 'RAF1', 'MAP2K1', 'MAPK1', 'MAPK3'],
    'EGFR': ['EGFR', 'ERBB2', 'ERBB3']
}

# Match axis genes to CCLE genes
available_axes = {}
for axis, genes in axis_genes.items():
    available = []
    for gene in genes:
        if gene in ccle_gene_symbols:
            available.append(ccle_gene_symbols[gene])
    if available:
        available_axes[axis] = available
        print(f"   {axis}: {len(available)}/{len(genes)} genes available")

if not available_axes:
    print("   ❌ No axes available!")
    exit()

# Compute axis scores for PDAC cell lines
axis_scores = pd.DataFrame(index=ccle_pdac.columns)
for axis, genes in available_axes.items():
    if len(genes) > 0:
        axis_scores[axis] = ccle_pdac.loc[genes].mean(axis=0)

# Remove duplicates
axis_scores = axis_scores[~axis_scores.index.duplicated(keep='first')]
print(f"   Axis scores: {axis_scores.shape}")

# Find common cell lines
axis_models = set(axis_scores.index)
prism_models = set(prism_pdac.columns)
common_models = sorted(list(axis_models & prism_models))
print(f"   Common cell lines: {len(common_models)}")

if len(common_models) < 5:
    print(f"   ❌ Too few common cell lines: {len(common_models)}")
    print("   ⚠️ This may be due to ID format mismatch.")
    print(f"   Sample axis models: {list(axis_models)[:5]}")
    print(f"   Sample prism models: {list(prism_models)[:5]}")
    exit()

# Align data
axis_common = axis_scores.loc[common_models]
prism_common = prism_pdac[common_models].T

print(f"   Axis common: {axis_common.shape}")
print(f"   PRISM common: {prism_common.shape}")

# Verify alignment
assert axis_common.shape[0] == prism_common.shape[0], "Sample count mismatch!"
assert axis_common.index.tolist() == prism_common.index.tolist(), "Sample order mismatch!"
print("   ✅ Alignment verified!")

# Compute correlations
print("   Computing drug-axis correlations...")
drug_axis_corrs = []

for drug in prism_common.columns:
    drug_response = prism_common[drug].values
    for axis in axis_common.columns:
        axis_score = axis_common[axis].values
        valid = ~(np.isnan(drug_response) | np.isnan(axis_score))
        if valid.sum() > 5:
            corr, p_val = pearsonr(drug_response[valid], axis_score[valid])
            drug_axis_corrs.append({
                'drug': drug,
                'axis': axis,
                'correlation': corr,
                'p_value': p_val,
                'n_cells': valid.sum()
            })

print(f"   Computed {len(drug_axis_corrs)} drug-axis correlations")

if len(drug_axis_corrs) == 0:
    print("   ❌ No correlations computed!")
    exit()

# ============================================================================
# STEP 6: PROJECT DRUGS ONTO LANDSCAPE
# ============================================================================

print("\n📊 STEP 6: Projecting drugs onto landscape...")

drug_axis_df = pd.DataFrame(drug_axis_corrs)
drug_axis_df.to_csv(RESULTS_DIR / 'X3_drug_axis_correlations.csv', index=False)
print(f"   ✅ Saved: X3_drug_axis_correlations.csv")

drug_axis_pivot = drug_axis_df.pivot(index='drug', columns='axis', values='correlation').fillna(0)
print(f"   Drug-axis matrix: {drug_axis_pivot.shape}")

# Compute axis vectors from TCGA landscape
tcga_expr_path = BASE / "data" / "processed" / "PAAD_expression_symbols.csv"
if not tcga_expr_path.exists():
    print(f"   ❌ TCGA expression not found: {tcga_expr_path}")
    exit()

tcga_expr = pd.read_csv(tcga_expr_path, index_col=0)
tcga_expr.columns = [c.replace('.', '-')[:12] for c in tcga_expr.columns]
print(f"   TCGA expression: {tcga_expr.shape}")

# Compute TCGA axis scores
tcga_axis_scores = pd.DataFrame(index=tcga_expr.columns)
for axis, genes in available_axes.items():
    if len(genes) > 0:
        available_genes = [g.split('(')[0].strip() for g in genes]
        available_genes = [g for g in available_genes if g in tcga_expr.index]
        if available_genes:
            tcga_axis_scores[axis] = tcga_expr.loc[available_genes].mean(axis=0)

# Filter to landscape samples
tcga_axis_scores = tcga_axis_scores.loc[landscape['sample_id']]
print(f"   TCGA axis scores: {tcga_axis_scores.shape}")

# Compute axis vectors
axis_vectors = {}
for axis in drug_axis_pivot.columns:
    if axis in tcga_axis_scores.columns:
        axis_score = tcga_axis_scores[axis].values
        corr_x, _ = pearsonr(axis_score, landscape['UMAP1'].values)
        corr_y, _ = pearsonr(axis_score, landscape['UMAP2'].values)
        corr_z, _ = pearsonr(axis_score, landscape['UMAP3'].values)
        axis_vectors[axis] = np.array([corr_x, corr_y, corr_z])
        print(f"   {axis} vector: ({corr_x:.3f}, {corr_y:.3f}, {corr_z:.3f})")

print("   Computing drug perturbation vectors...")
drug_forces = []

for drug in drug_axis_pivot.index:
    drug_corrs = drug_axis_pivot.loc[drug].values
    force_vector = np.zeros(3)
    for i, axis in enumerate(drug_axis_pivot.columns):
        if axis in axis_vectors:
            force_vector += drug_corrs[i] * axis_vectors[axis]

    force_magnitude = np.linalg.norm(force_vector)

    drug_forces.append({
        'drug': drug,
        'force_magnitude': force_magnitude,
        'force_x': force_vector[0],
        'force_y': force_vector[1],
        'force_z': force_vector[2]
    })

force_df = pd.DataFrame(drug_forces)
force_df = force_df.sort_values('force_magnitude', ascending=False)

print(f"   Computed perturbations for {len(force_df)} drugs")
print(f"   Force magnitude range: [{force_df['force_magnitude'].min():.4f}, {force_df['force_magnitude'].max():.4f}]")
print(f"   Force magnitude mean: {force_df['force_magnitude'].mean():.4f}")

force_df.to_csv(RESULTS_DIR / 'X3_drug_force_vectors.csv', index=False)
print(f"   ✅ Saved: X3_drug_force_vectors.csv")

# Top drugs
top20 = force_df.head(20)
top20.to_csv(RESULTS_DIR / 'X3_top20_drug_forces.csv', index=False)
print(f"   ✅ Saved: X3_top20_drug_forces.csv")

# ============================================================================
# STEP 7: GENERATE VISUALIZATIONS
# ============================================================================

print("\n📊 STEP 7: Generating visualizations...")

# 7.1: Force distribution
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(force_df['force_magnitude'], bins=30, color='#2E86AB', edgecolor='black', alpha=0.7)
ax.axvline(force_df['force_magnitude'].mean(), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {force_df["force_magnitude"].mean():.4f}')
ax.set_xlabel('Perturbation Magnitude')
ax.set_ylabel('Number of Drugs')
ax.set_title('Drug Perturbation Magnitude Distribution')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X3_force_distribution.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: X3_force_distribution.png")

# 7.2: Top 20 drugs
fig, ax = plt.subplots(figsize=(12, 8))
top20_plot = force_df.head(20)
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top20_plot)))
ax.barh(range(len(top20_plot)), top20_plot['force_magnitude'], color=colors)
ax.set_yticks(range(len(top20_plot)))
ax.set_yticklabels([d[:30] + '...' if len(d) > 30 else d for d in top20_plot['drug']], fontsize=8)
ax.set_xlabel('Perturbation Magnitude')
ax.set_title('Top 20 Drugs by Perturbation Magnitude')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'X3_top20_drugs.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: X3_top20_drugs.png")

# ============================================================================
# STEP 8: VALIDATION REPORT
# ============================================================================

print("\n📊 STEP 8: Generating validation report...")

report = f"""
================================================================================
X3 — DRUG PERTURBATION ANALYSIS
VALIDATION REPORT
================================================================================

Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

DATA SOURCES
--------------------------------------------------------------------------------
CCLE PDAC cell lines: {len(pdac_cells)}
CCLE PDAC expression: {ccle_pdac.shape[0]} genes × {ccle_pdac.shape[1]} cell lines
PRISM PDAC drug response: {prism_pdac.shape[0]} drugs × {prism_pdac.shape[1]} cell lines
Common cell lines: {len(common_models)}
Alignment status: {'✅ PASSED' if len(common_models) >= 5 else '❌ FAILED'}

AXES
--------------------------------------------------------------------------------
"""

for axis, genes in available_axes.items():
    gene_symbols = [g.split('(')[0].strip() for g in genes]
    report += f"  {axis}: {len(genes)} genes\n"

report += f"""
DRUG-AXIS CORRELATIONS
--------------------------------------------------------------------------------
Total correlations: {len(drug_axis_corrs)}
Number of drugs: {len(drug_axis_pivot)}
Number of axes: {len(drug_axis_pivot.columns)}

DRUG PERTURBATIONS
--------------------------------------------------------------------------------
Total drugs: {len(force_df)}
Force magnitude range: [{force_df['force_magnitude'].min():.4f}, {force_df['force_magnitude'].max():.4f}]
Force magnitude mean: {force_df['force_magnitude'].mean():.4f}
Force magnitude std: {force_df['force_magnitude'].std():.4f}

TOP 10 DRUGS
--------------------------------------------------------------------------------
"""

for i, row in force_df.head(10).iterrows():
    drug_name = str(row['drug'])[:40] + '...' if len(str(row['drug'])) > 40 else str(row['drug'])
    report += f"  {i+1}. {drug_name}: magnitude = {row['force_magnitude']:.4f}\n"

report += f"""
VALIDATION STATUS
--------------------------------------------------------------------------------
[OK] CCLE sample info loaded
[OK] PDAC cell lines filtered
[OK] CCLE expression loaded
[OK] PRISM drug response loaded
[OK] Drug-axis correlations computed
[OK] Drug perturbation vectors computed
[OK] Visualizations generated
[OK] All outputs saved

IMPORTANT LIMITATIONS
--------------------------------------------------------------------------------
1. These are COMPUTATIONAL predictions based on cell line data
2. Cell line responses ≠ patient responses
3. Requires experimental validation
4. Should be interpreted as "candidate perturbations" not "drug forces"

RECOMMENDATION
--------------------------------------------------------------------------------
Proceed to X4 (Landscape Biology)
"""

with open(RESULTS_DIR / 'X3_validation_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print(f"   ✅ Saved: X3_validation_report.txt")

print("\n" + "=" * 80)
print("✅ X3 DRUG PERTURBATION ANALYSIS COMPLETE!")
print("=" * 80)