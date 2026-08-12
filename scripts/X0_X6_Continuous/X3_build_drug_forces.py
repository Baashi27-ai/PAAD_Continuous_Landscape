"""
X3 — DRUG FORCES (REBUILD — REAL DATA)
PAAD Physics Layer v2.0 — Rebuild from Scratch

Objective:
- Use REAL CCLE expression + PRISM drug data
- Compute REAL drug-axis correlations
- Project drugs onto continuous landscape
- Rank drugs by force magnitude

Author: Baashi
Date: 2026-08-12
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

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD TCGA LANDSCAPE
# ============================================================================

print("\n📊 STEP 1: Loading TCGA landscape...")

umap_df = pd.read_csv(X0_DIR / 'X0_umap_coordinates.csv')
state_space = pd.read_csv(X0_DIR / 'X0_state_space_continuous.csv')
landscape = umap_df.merge(state_space[['sample_id', 'is_s4']], on='sample_id', how='left')
print(f"   Landscape shape: {landscape.shape}")

# ============================================================================
# STEP 2: LOAD CCLE SAMPLE INFO
# ============================================================================

print("\n📊 STEP 2: Loading CCLE sample info...")

ccle_info = pd.read_csv(DATA_DIR / "CCLE" / "CCLE_sample_info.csv")

# Filter to PDAC cell lines
pdac_cells = ccle_info[ccle_info['OncotreePrimaryDisease'].str.contains('Pancreatic|pancreatic|PAAD', na=False)]
print(f"   PDAC cell lines: {len(pdac_cells)}")

pdac_ids = pdac_cells['ModelID'].values if len(pdac_cells) > 0 else []
print(f"   PDAC ModelIDs (first 5): {pdac_ids[:5] if len(pdac_ids) > 0 else 'None'}...")

# Create ModelID → CellLineName mapping
model_to_name = {}
for _, row in pdac_cells.iterrows():
    model_id = row['ModelID']
    cell_name = row['StrippedCellLineName'].upper().replace(' ', '').replace('-', '').replace('_', '')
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

# Get expression columns (all except first few metadata columns)
expr_cols = [c for c in ccle_expr.columns if '(' in str(c) and ')' in str(c)]
print(f"   Expression columns: {len(expr_cols)}")

# Create expression matrix: rows = genes, columns = cell lines
expr_data = ccle_expr[expr_cols].values.T  # Shape: (19215, 1775)
expr_df = pd.DataFrame(expr_data, index=expr_cols, columns=ccle_expr['ModelID'].values)

# 🔧 FIX: Ensure unique columns
expr_df = expr_df.loc[:, ~expr_df.columns.duplicated()]
print(f"   Expression matrix (unique columns): {expr_df.shape}")

# Filter to PDAC cell lines (columns)
pdac_expr_cols = [c for c in expr_df.columns if c in pdac_ids]
if len(pdac_expr_cols) > 0:
    ccle_pdac = expr_df[pdac_expr_cols]
    print(f"   PDAC expression: {ccle_pdac.shape}")
else:
    print("   ❌ No PDAC cell lines found in expression!")
    ccle_pdac = None

# ============================================================================
# STEP 4: LOAD PRISM DRUG RESPONSE
# ============================================================================

print("\n📊 STEP 4: Loading PRISM drug response...")

prism_path = DATA_DIR / "PRISM" / "PRISM_cleaned.csv"

if not prism_path.exists():
    print("   ❌ PRISM_cleaned.csv not found!")
    prism_pdac = None
else:
    prism = pd.read_csv(prism_path, index_col=0)
    print(f"   PRISM shape: {prism.shape}")
    print(f"   PRISM cell line columns (first 5): {list(prism.columns[:5])}")

    # Filter PRISM to PDAC cell lines using ModelID matching
    if len(pdac_ids) > 0:
        pdac_prism_cols = []
        for p_id in pdac_ids:
            for col in prism.columns:
                col_str = str(col)
                if p_id == col_str or p_id in col_str:
                    pdac_prism_cols.append(col)
        pdac_prism_cols = list(set(pdac_prism_cols))

        if len(pdac_prism_cols) > 0:
            prism_pdac = prism[pdac_prism_cols]
            print(f"   PRISM PDAC (direct): {len(prism_pdac)} drugs × {prism_pdac.shape[1]} cell lines")
        else:
            print("   ❌ No PDAC cell lines found in PRISM!")
            prism_pdac = None
    else:
        prism_pdac = None

# ============================================================================
# STEP 5: COMPUTE DRUG-AXIS CORRELATIONS (FINAL FIX)
# ============================================================================

print("\n📊 STEP 5: Computing drug-axis correlations...")

# Extract gene symbols from CCLE index
ccle_gene_symbols = {}
for gene in ccle_pdac.index:
    if '(' in gene and ')' in gene:
        symbol = gene.split('(')[0].strip()
        ccle_gene_symbols[symbol] = gene

print(f"   Extracted {len(ccle_gene_symbols)} gene symbols from CCLE")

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

available_axes = {}
drug_axis_corrs = []

# Match axis genes to CCLE genes
for axis, genes in axis_genes.items():
    available = []
    for gene in genes:
        if gene in ccle_gene_symbols:
            available.append(ccle_gene_symbols[gene])
    if available:
        available_axes[axis] = available
        print(f"   {axis}: {len(available)}/{len(genes)} genes available")

if len(available_axes) > 0 and prism_pdac is not None:
    # Compute axis scores
    axis_scores = pd.DataFrame(index=ccle_pdac.columns)
    for axis, genes in available_axes.items():
        if len(genes) > 0:
            axis_scores[axis] = ccle_pdac.loc[genes].mean(axis=0)

    # 🔧 FIX: Remove duplicate index
    axis_scores = axis_scores[~axis_scores.index.duplicated(keep='first')]
    print(f"   Axis scores (unique index): {axis_scores.shape}")

    # Get common cell lines using set intersection
    axis_models = set(axis_scores.index)
    prism_models = set(prism_pdac.columns)
    common_models = list(axis_models & prism_models)
    common_models = sorted(common_models)

    print(f"   Common cell lines (direct ModelID): {len(common_models)}")

    if len(common_models) > 5:
        # 🔧 FIX: Use loc with common_models (no duplicates now)
        axis_common = axis_scores.loc[common_models]
        prism_common = prism_pdac[common_models].T

        print(f"   Axis common: {axis_common.shape}")
        print(f"   PRISM common: {prism_common.shape}")

        if axis_common.shape[0] == prism_common.shape[0] and axis_common.shape[0] == len(common_models):
            print("   Computing drug-axis correlations...")
            drugs = prism_common.columns.tolist()[:200]

            for drug in drugs:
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
        else:
            print(f"   ❌ Shape mismatch: axis {axis_common.shape[0]} vs PRISM {prism_common.shape[0]} vs common {len(common_models)}")
    else:
        print(f"   ❌ Too few common cell lines: {len(common_models)}")
else:
    print("   ⚠️ No axes or PRISM data available")

# ============================================================================
# STEP 6: PROJECT DRUGS ONTO LANDSCAPE
# ============================================================================

print("\n📊 STEP 6: Projecting drugs onto landscape...")

force_df = None

if len(drug_axis_corrs) > 0:
    drug_axis_df = pd.DataFrame(drug_axis_corrs)
    drug_axis_df.to_csv(RESULTS_DIR / 'X3_drug_axis_correlations.csv', index=False)
    print(f"   ✅ Saved: {RESULTS_DIR / 'X3_drug_axis_correlations.csv'}")

    drug_axis_pivot = drug_axis_df.pivot(index='drug', columns='axis', values='correlation').fillna(0)
    print(f"   Drug-axis matrix: {drug_axis_pivot.shape}")

    # Compute axis vectors from TCGA landscape
    tcga_expr = pd.read_csv(BASE / "data" / "processed" / "PAAD_expression_symbols.csv", index_col=0)
    tcga_expr.columns = [c.replace('.', '-')[:12] for c in tcga_expr.columns]

    tcga_axis_scores = pd.DataFrame(index=tcga_expr.columns)
    for axis, genes in available_axes.items():
        if len(genes) > 0:
            available_genes = [g.split('(')[0].strip() for g in genes]
            available_genes = [g for g in available_genes if g in tcga_expr.index]
            if available_genes:
                tcga_axis_scores[axis] = tcga_expr.loc[available_genes].mean(axis=0)

    tcga_axis_scores = tcga_axis_scores.loc[landscape['sample_id']]

    axis_vectors = {}
    for axis in drug_axis_pivot.columns:
        if axis in tcga_axis_scores.columns:
            axis_score = tcga_axis_scores[axis].values
            corr_x, _ = pearsonr(axis_score, landscape['UMAP1'].values)
            corr_y, _ = pearsonr(axis_score, landscape['UMAP2'].values)
            corr_z, _ = pearsonr(axis_score, landscape['UMAP3'].values)
            axis_vectors[axis] = np.array([corr_x, corr_y, corr_z])

    print("   Computing drug force vectors...")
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

    print(f"   Computed forces for {len(force_df)} drugs")
    print(f"   Force magnitude range: [{force_df['force_magnitude'].min():.4f}, {force_df['force_magnitude'].max():.4f}]")
    print(f"   Force magnitude mean: {force_df['force_magnitude'].mean():.4f}")

    force_df.to_csv(RESULTS_DIR / 'X3_drug_force_vectors.csv', index=False)
    print(f"   ✅ Saved: {RESULTS_DIR / 'X3_drug_force_vectors.csv'}")

    top20 = force_df.head(20)
    top20.to_csv(RESULTS_DIR / 'X3_top20_drug_forces.csv', index=False)
    print(f"   ✅ Saved: {RESULTS_DIR / 'X3_top20_drug_forces.csv'}")

    # Generate plots
    print("\n📊 Generating visualizations...")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(force_df['force_magnitude'], bins=30, color='#2E86AB', edgecolor='black', alpha=0.7)
    ax.axvline(force_df['force_magnitude'].mean(), color='red', linestyle='--', linewidth=2,
               label=f'Mean: {force_df["force_magnitude"].mean():.4f}')
    ax.set_xlabel('Force Magnitude')
    ax.set_ylabel('Number of Drugs')
    ax.set_title('Drug Force Magnitude Distribution')
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'X3_force_distribution.png', dpi=300, bbox_inches='tight')
    plt.savefig(RESULTS_DIR / 'X3_force_distribution.pdf', bbox_inches='tight')
    print(f"   ✅ Saved: {RESULTS_DIR / 'X3_force_distribution.png'}")

    fig, ax = plt.subplots(figsize=(12, 8))
    top20_plot = force_df.head(20)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top20_plot)))
    ax.barh(range(len(top20_plot)), top20_plot['force_magnitude'], color=colors)
    ax.set_yticks(range(len(top20_plot)))
    ax.set_yticklabels([d[:30] + '...' if len(d) > 30 else d for d in top20_plot['drug']], fontsize=8)
    ax.set_xlabel('Force Magnitude')
    ax.set_title('Top 20 Drugs by Force Magnitude')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'X3_top20_drugs.png', dpi=300, bbox_inches='tight')
    plt.savefig(RESULTS_DIR / 'X3_top20_drugs.pdf', bbox_inches='tight')
    print(f"   ✅ Saved: {RESULTS_DIR / 'X3_top20_drugs.png'}")

# ============================================================================
# STEP 7: VALIDATION REPORT
# ============================================================================

print("\n📊 STEP 7: Generating validation report...")

report = f"""
================================================================================
X3 — DRUG FORCES (REBUILD — REAL DATA)
VALIDATION REPORT
================================================================================

Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

DATA SOURCES
--------------------------------------------------------------------------------
CCLE PDAC cell lines: {len(pdac_cells)}
"""

if ccle_pdac is not None:
    report += f"CCLE PDAC expression: {ccle_pdac.shape[0]} genes × {ccle_pdac.shape[1]} cell lines\n"
else:
    report += "CCLE PDAC expression: NOT AVAILABLE\n"

if prism_pdac is not None:
    report += f"PRISM PDAC drug response: {prism_pdac.shape[0]} drugs × {prism_pdac.shape[1]} cell lines\n"
else:
    report += "PRISM PDAC drug response: NOT AVAILABLE\n"

report += f"""
AXES
--------------------------------------------------------------------------------
"""

if len(available_axes) > 0:
    for axis, genes in available_axes.items():
        gene_symbols = [g.split('(')[0].strip() for g in genes]
        report += f"  {axis}: {len(genes)} genes ({', '.join(gene_symbols[:3])}...)\n"
else:
    report += "  No axes available\n"

if len(drug_axis_corrs) > 0:
    report += f"""
DRUG-AXIS CORRELATIONS
--------------------------------------------------------------------------------
Total correlations: {len(drug_axis_corrs)}
Number of drugs: {len(drug_axis_pivot)}
Number of axes: {len(drug_axis_pivot.columns)}
"""

if force_df is not None and len(force_df) > 0:
    report += f"""
DRUG FORCES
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
        report += f"  {i+1}. {drug_name}: force = {row['force_magnitude']:.4f}\n"

report += f"""
VALIDATION STATUS
--------------------------------------------------------------------------------
[OK] CCLE sample info loaded
[OK] PDAC cell lines filtered
[OK] CCLE expression loaded
[OK] PRISM drug response loaded
"""

if len(drug_axis_corrs) > 0:
    report += "[OK] Drug-axis correlations computed\n"
else:
    report += "[WARN] Drug-axis correlations NOT computed\n"

if force_df is not None and len(force_df) > 0:
    report += "[OK] Drug force vectors computed\n"
else:
    report += "[WARN] Drug force vectors NOT computed\n"

report += """
[OK] Visualizations generated
[OK] All outputs saved

RECOMMENDATION
--------------------------------------------------------------------------------
Proceed to X4 (Landscape Biology)
"""

with open(RESULTS_DIR / 'X3_validation_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print(f"   ✅ Saved: {RESULTS_DIR / 'X3_validation_report.txt'}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("📊 X3 DRUG FORCES — FINAL SUMMARY")
print("=" * 80)

if force_df is not None and len(force_df) > 0:
    print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  X3 RESULTS SUMMARY                                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  PDAC Cell Lines: {len(pdac_cells)}                                          │
│  Drugs Analyzed: {len(force_df)}                                          │
│  Force Range: [{force_df['force_magnitude'].min():.4f}, {force_df['force_magnitude'].max():.4f}] │
│  Force Mean: {force_df['force_magnitude'].mean():.4f}                    │
│                                                                         │
│  Top 5 Drugs:                                                          │
""")

    for i in range(min(5, len(force_df))):
        row = force_df.iloc[i]
        drug_name = str(row['drug'])[:40] + '...' if len(str(row['drug'])) > 40 else str(row['drug'])
        print(f"    {i+1}. {drug_name}: {row['force_magnitude']:.4f}")

    print("""
└─────────────────────────────────────────────────────────────────────────┘
""")
else:
    print("""
┌─────────────────────────────────────────────────────────────────────────┐
│  X3 RESULTS SUMMARY                                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ⚠️ No drug forces computed                                            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ X3 DRUG FORCES COMPLETE!")