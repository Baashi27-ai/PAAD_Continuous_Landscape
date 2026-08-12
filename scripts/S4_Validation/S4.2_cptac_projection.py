"""
S4.2 — CPTAC EXTERNAL VALIDATION: Project CPTAC onto TCGA Landscape
PAAD Physics Layer v2.0 — Continuous Landscape

Objective:
- Load TCGA-trained models (scaler, PCA, UMAP, KMeans)
- Project CPTAC expression data onto TCGA landscape
- Assign basin labels to CPTAC samples
- Merge with CPTAC sample clinical data for survival

Author: Baashi
Date: 2026-08-11
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Results"
S4_2_DIR = RESULTS_DIR / "S4.2_CPTAC_Validation"

# Create directories
CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
S4_2_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print(f"✅ S4.2 directory: {S4_2_DIR}")
print("=" * 80)

# ============================================================================
# STEP 0: UNDERSTAND CPTAC FILE STRUCTURE
# ============================================================================

print("\n📊 STEP 0: Checking CPTAC file structure...")

cptac_expr_path = BASE / "data" / "raw" / "CPTAC" / "paad_cptac_2021" / "data_mrna_seq_v2_rsem.txt"

if not cptac_expr_path.exists():
    print(f"   ❌ CPTAC expression file not found!")
    exit()

# Read first few lines to understand structure
with open(cptac_expr_path, 'r') as f:
    lines = f.readlines()
    print(f"   Total lines: {len(lines)}")
    print(f"   Line 0: {lines[0].strip()[:100]}...")
    print(f"   Line 1: {lines[1].strip()[:100]}...")
    print(f"   Line 2: {lines[2].strip()[:100]}...")
    print(f"   Line 3: {lines[3].strip()[:100]}...")
    print(f"   Line 4: {lines[4].strip()[:100]}...")

# ============================================================================
# STEP 1: LOAD CPTAC EXPRESSION WITH CORRECT HEADER
# ============================================================================

print("\n📊 STEP 1: Loading CPTAC expression data...")

# 🔧 FIX: The file has NO header row at line 4. The actual header is at line 0.
# Line 0: Hugo_Symbol, Entrez_Gene_Id, C3L-02899, ...
# So we DON'T skip any rows - just read normally
cptac_expr = pd.read_csv(cptac_expr_path, sep='\t')

print(f"   CPTAC expression shape: {cptac_expr.shape}")
print(f"   Columns (first 10): {list(cptac_expr.columns[:10])}")

# Check if we have Hugo_Symbol column
if 'Hugo_Symbol' not in cptac_expr.columns:
    print("   ❌ Hugo_Symbol not found! Looking for gene column...")
    # Try to find the gene column
    for col in cptac_expr.columns:
        if 'gene' in col.lower() or 'symbol' in col.lower():
            print(f"   Found gene column: {col}")
            cptac_expr.rename(columns={col: 'Hugo_Symbol'}, inplace=True)
            break
    else:
        # If no gene column found, use first column as gene
        print(f"   Using first column as gene: {cptac_expr.columns[0]}")
        cptac_expr.rename(columns={cptac_expr.columns[0]: 'Hugo_Symbol'}, inplace=True)

# Get sample columns (all except Hugo_Symbol and Entrez_Gene_Id)
sample_cols = [c for c in cptac_expr.columns if c not in ['Hugo_Symbol', 'Entrez_Gene_Id']]
print(f"   CPTAC samples: {len(sample_cols)}")
print(f"   Sample IDs (first 5): {sample_cols[:5]}")

# Set index to Hugo_Symbol (gene symbols)
cptac_expr.set_index('Hugo_Symbol', inplace=True)

# Remove rows with missing or invalid gene symbols
cptac_expr = cptac_expr.dropna()
cptac_expr = cptac_expr[~cptac_expr.index.duplicated(keep='first')]

print(f"   After cleaning: {len(cptac_expr)} genes with symbols")

# Transpose: samples as rows, genes as columns
cptac_df = cptac_expr[sample_cols].T
print(f"   CPTAC matrix: {cptac_df.shape}")

# ============================================================================
# STEP 2: LOAD TCGA DATA
# ============================================================================

print("\n📊 STEP 2: Loading TCGA data...")

# Load TCGA expression
tcga_tpm_path = BASE / "data" / "processed" / "PAAD_expression_symbols.csv"
tcga_expr = pd.read_csv(tcga_tpm_path, index_col=0)
print(f"   TCGA expression shape: {tcga_expr.shape}")

# Clean TCGA sample IDs
tcga_expr.columns = [c.replace('.', '-')[:12] for c in tcga_expr.columns]

# Load TCGA state space
tcga_state = pd.read_csv(
    BASE / "results" / "X0_state_space" / "PAAD_state_space_TCGA.csv"
)
tcga_state['sample_id'] = tcga_state['sample'].astype(str).str.replace('.', '-')
tcga_state['sample_id'] = tcga_state['sample_id'].str[:12]

# Filter TCGA expression to match state samples
valid_samples = set(tcga_state['sample_id'])
tcga_expr = tcga_expr[[c for c in tcga_expr.columns if c in valid_samples]]
print(f"   TCGA expression after filtering: {tcga_expr.shape}")

# Transpose: samples as rows, genes as columns
tcga_data = tcga_expr.T
tcga_genes = tcga_expr.index.tolist()
print(f"   TCGA data for training: {tcga_data.shape}")
print(f"   TCGA genes: {len(tcga_genes)}")

# Log2 transform if needed
if tcga_data.values.max() > 1000:
    print("   Applying log2(TPM+1) transformation...")
    tcga_data = np.log2(tcga_data + 1)

# ============================================================================
# STEP 3: FIND COMMON GENES AND ALIGN
# ============================================================================

print("\n📊 STEP 3: Finding common genes and aligning...")

# Get TCGA genes
tcga_genes_set = set(tcga_genes)
cptac_genes_set = set(cptac_df.columns)

# Find common genes
common_genes = list(tcga_genes_set & cptac_genes_set)
print(f"   Common genes: {len(common_genes)}")

if len(common_genes) < 100:
    print("   ⚠️ Very few common genes! Trying case-insensitive...")
    tcga_genes_lower = {g.lower(): g for g in tcga_genes}
    cptac_genes_lower = {g.lower(): g for g in cptac_df.columns}
    common_lower = set(tcga_genes_lower.keys()) & set(cptac_genes_lower.keys())
    common_genes = [tcga_genes_lower[g] for g in common_lower]
    print(f"   Common genes (case-insensitive): {len(common_genes)}")

if len(common_genes) < 100:
    print("   ❌ Too few common genes for projection!")
    exit()

# Filter TCGA to only common genes
tcga_data_filtered = tcga_data[common_genes]
print(f"   TCGA data filtered: {tcga_data_filtered.shape}")

# Filter CPTAC to common genes
cptac_subset = cptac_df[common_genes]
print(f"   CPTAC subset: {cptac_subset.shape}")

# ============================================================================
# STEP 4: TRAIN MODELS ON TCGA (WITH COMMON GENES ONLY)
# ============================================================================

print("\n📊 STEP 4: Training models on TCGA (common genes only)...")

# Standardize
print("   Training StandardScaler...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(tcga_data_filtered.values)
print(f"   Scaled matrix shape: {X_scaled.shape}")

# PCA
print("   Training PCA...")
pca = PCA(n_components=50)
X_pca = pca.fit_transform(X_scaled)
print(f"   PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")

# UMAP
print("   Training UMAP...")
umap_model = umap.UMAP(
    n_neighbors=15,
    n_components=3,
    metric='cosine',
    min_dist=0.1,
    spread=1.0,
    random_state=42,
    verbose=False
)
X_umap = umap_model.fit_transform(X_pca)
print(f"   UMAP shape: {X_umap.shape}")

# KMeans
print("   Training KMeans...")
kmeans = KMeans(n_clusters=6, n_init=50, random_state=42)
kmeans.fit(X_umap)
print(f"   KMeans cluster centers: {kmeans.cluster_centers_.shape}")

# Save models
model_dir = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Models"
model_dir.mkdir(parents=True, exist_ok=True)

with open(model_dir / 'pca_model.pkl', 'wb') as f:
    pickle.dump(pca, f)
with open(model_dir / 'umap_model.pkl', 'wb') as f:
    pickle.dump(umap_model, f)
with open(model_dir / 'scaler_model.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open(model_dir / 'kmeans_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)
with open(model_dir / 'common_genes.pkl', 'wb') as f:
    pickle.dump(common_genes, f)

print(f"   ✅ Models saved to: {model_dir}")

# ============================================================================
# STEP 5: PROJECT CPTAC ONTO TCGA LANDSCAPE
# ============================================================================

print("\n📊 STEP 5: Projecting CPTAC onto TCGA landscape...")

# Log2 transform CPTAC if needed
if cptac_subset.values.max() > 1000:
    print("   Applying log2(TPM+1) transformation to CPTAC...")
    cptac_subset = np.log2(cptac_subset + 1)

# Scale CPTAC data using TCGA scaler
cptac_scaled = scaler.transform(cptac_subset.values)

# PCA
cptac_pca = pca.transform(cptac_scaled)

# UMAP
cptac_umap = umap_model.transform(cptac_pca)

# KMeans prediction
cptac_basins = kmeans.predict(cptac_umap)

# Soft assignments
distances = cdist(cptac_umap, kmeans.cluster_centers_)
stability = 1 / (1 + distances.min(axis=1))

print(f"   CPTAC projected: {len(cptac_basins)} samples")
print(f"   Basin distribution:")
basin_counts = pd.Series(cptac_basins).value_counts().sort_index()
for b, count in basin_counts.items():
    print(f"      Basin {b}: {count} samples ({count/len(cptac_basins)*100:.1f}%)")

# ============================================================================
# STEP 6: LOAD CPTAC SAMPLE CLINICAL DATA
# ============================================================================

print("\n📊 STEP 6: Loading CPTAC sample clinical data...")

cptac_sample_clinical_path = BASE / "data" / "raw" / "CPTAC" / "paad_cptac_2021" / "data_clinical_sample.txt"

if not cptac_sample_clinical_path.exists():
    print(f"   ❌ CPTAC sample clinical file not found!")
    exit()

cptac_sample_clinical = pd.read_csv(cptac_sample_clinical_path, sep='\t', skiprows=4)
print(f"   CPTAC sample clinical shape: {cptac_sample_clinical.shape}")
print(f"   Columns: {list(cptac_sample_clinical.columns)}")

if 'SAMPLE_ID' not in cptac_sample_clinical.columns:
    print("   ❌ No SAMPLE_ID column found!")
    exit()

# Clean sample IDs
cptac_sample_clinical['sample_id'] = cptac_sample_clinical['SAMPLE_ID'].astype(str).str[:12]

# ============================================================================
# STEP 7: CREATE CPTAC BASIN ASSIGNMENTS
# ============================================================================

print("\n📊 STEP 7: Creating CPTAC basin assignments...")

cptac_basin_df = pd.DataFrame({
    'sample': cptac_subset.index,
    'sample_id': [s[:12] for s in cptac_subset.index],
    'basin': cptac_basins,
    'is_s4': (cptac_basins == 4).astype(int),
    'stability': stability,
    'UMAP1': cptac_umap[:, 0],
    'UMAP2': cptac_umap[:, 1],
    'UMAP3': cptac_umap[:, 2]
})

print(f"   CPTAC basin assignments: {len(cptac_basin_df)} samples")
print(f"   S4 samples: {cptac_basin_df['is_s4'].sum()} ({cptac_basin_df['is_s4'].mean()*100:.1f}%)")

# ============================================================================
# STEP 8: MERGE WITH SAMPLE CLINICAL
# ============================================================================

print("\n📊 STEP 8: Merging CPTAC basin with sample clinical...")

cptac_merged = cptac_sample_clinical.merge(
    cptac_basin_df[['sample_id', 'basin', 'is_s4', 'stability']],
    on='sample_id',
    how='inner'
)

print(f"   Matched CPTAC samples: {len(cptac_merged)}")

# ============================================================================
# STEP 9: LOAD PATIENT CLINICAL FOR SURVIVAL
# ============================================================================

print("\n📊 STEP 9: Loading CPTAC patient clinical for survival...")

cptac_patient_clinical_path = BASE / "data" / "raw" / "CPTAC" / "paad_cptac_2021" / "data_clinical_patient.txt"

if cptac_patient_clinical_path.exists():
    cptac_patient_clinical = pd.read_csv(cptac_patient_clinical_path, sep='\t', skiprows=4)
    print(f"   Patient clinical shape: {cptac_patient_clinical.shape}")
    print(f"   Columns: {list(cptac_patient_clinical.columns)}")
    
    # Clean patient IDs
    cptac_patient_clinical['patient_id'] = cptac_patient_clinical['PATIENT_ID'].astype(str).str[:12]
    
    # Extract survival
    cptac_patient_clinical['os_months'] = pd.to_numeric(cptac_patient_clinical['FOLLOW_UP_DAYS'], errors='coerce') / 30.44
    cptac_patient_clinical['os_status'] = cptac_patient_clinical['VITAL_STATUS'].map({
        'DECEASED': 1, 'deceased': 1, 'LIVING': 0, 'living': 0, 'Alive': 0
    })
    cptac_patient_clinical['os_status'] = pd.to_numeric(cptac_patient_clinical['os_status'], errors='coerce')
    
    # Merge sample clinical with patient clinical
    cptac_sample_clinical['patient_id'] = cptac_sample_clinical['PATIENT_ID'].astype(str).str[:12]
    
    cptac_clinical_merged = cptac_sample_clinical.merge(
        cptac_patient_clinical[['patient_id', 'os_months', 'os_status']],
        on='patient_id',
        how='left'
    )
    
    print(f"   Clinical merged shape: {cptac_clinical_merged.shape}")
    
    # Merge with basin assignments
    cptac_merged = cptac_clinical_merged.merge(
        cptac_basin_df[['sample_id', 'basin', 'is_s4', 'stability']],
        on='sample_id',
        how='inner'
    )
    
    print(f"   Final merged samples: {len(cptac_merged)}")
    
    # Check survival data
    valid_survival = cptac_merged.dropna(subset=['os_months', 'os_status'])
    print(f"   Samples with survival data: {len(valid_survival)}")
    
    if len(valid_survival) > 0:
        print(f"   S4 with survival: {valid_survival['is_s4'].sum()}")
        print(f"   S4 percentage: {valid_survival['is_s4'].mean()*100:.1f}%")
else:
    print("   ⚠️ Patient clinical file not found!")

# ============================================================================
# STEP 10: SAVE RESULTS
# ============================================================================

print("\n📊 STEP 10: Saving results...")

# Save basin assignments
cptac_basin_df.to_csv(S4_2_DIR / 'cptac_basin_assignments.csv', index=False)
print(f"   ✅ Saved: {S4_2_DIR / 'cptac_basin_assignments.csv'}")

# Save merged data
if len(cptac_merged) > 0:
    cptac_merged.to_csv(S4_2_DIR / 'cptac_survival_merged.csv', index=False)
    print(f"   ✅ Saved: {S4_2_DIR / 'cptac_survival_merged.csv'}")
    
    # Also save to main Results folder for S4.3
    cptac_basin_df.to_csv(RESULTS_DIR / 'cptac_basin_assignments.csv', index=False)
    cptac_merged.to_csv(RESULTS_DIR / 'cptac_survival_merged.csv', index=False)
    print(f"   ✅ Also saved to: {RESULTS_DIR}")

# Save summary
summary = {
    'tcga_training_samples': len(tcga_data),
    'cptac_samples_total': len(cptac_subset),
    'cptac_samples_projected': len(cptac_basin_df),
    'cptac_samples_with_survival': len(cptac_merged) if len(cptac_merged) > 0 else 0,
    'common_genes': len(common_genes),
    'basin_distribution': basin_counts.to_dict(),
    's4_count': cptac_basin_df['is_s4'].sum(),
    's4_percent': cptac_basin_df['is_s4'].mean() * 100
}

summary_df = pd.DataFrame([summary])
summary_df.to_csv(S4_2_DIR / 'cptac_projection_summary.csv', index=False)
print(f"   ✅ Saved summary: {S4_2_DIR / 'cptac_projection_summary.csv'}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("📊 S4.2 CPTAC PROJECTION — FINAL SUMMARY")
print("=" * 80)

print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  CPTAC PROJECTION SUMMARY                                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  TCGA training samples:        {len(tcga_data)}                         │
│  CPTAC samples projected:      {len(cptac_basin_df)}                   │
│  Common genes:                 {len(common_genes)}                     │
│  CPTAC samples with survival:  {len(cptac_merged) if len(cptac_merged) > 0 else 0} │
│                                                                         │
│  Basin distribution:                                                   │
""")

for b, count in basin_counts.items():
    print(f"     Basin {b}: {count} ({count/len(cptac_basin_df)*100:.1f}%)")

print(f"""
│                                                                         │
│  S4 (Basal-like):             {cptac_basin_df['is_s4'].sum()} ({cptac_basin_df['is_s4'].mean()*100:.1f}%) │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

if len(cptac_merged) > 0:
    valid_survival = cptac_merged.dropna(subset=['os_months', 'os_status'])
    if len(valid_survival) > 0:
        print("\n✅ CPTAC projection complete! Ready for S4.3 meta-analysis.")
        print(f"   {len(valid_survival)} samples with survival data")
    else:
        print("\n⚠️ CPTAC merged, but no survival data available.")
else:
    print("\n⚠️ No CPTAC samples matched with survival data.")

print(f"\n✅ Results saved to: {S4_2_DIR}")