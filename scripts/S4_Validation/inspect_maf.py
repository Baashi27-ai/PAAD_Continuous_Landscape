"""
Inspect TCGA-PAAD MAF Mutation File
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Path to MAF file
maf_path = "D:/Baashi/PAAD_Physics_Layer/Rebuild_PAAD_Continuous/S4_Deep_Validation/Data/TCGA_PAAD_ALL_Mutations.maf"

print("=" * 80)
print("🔍 INSPECTING TCGA-PAAD MAF FILE")
print("=" * 80)

# Load MAF file (skip GDC headers starting with #)
print("\n📊 Loading MAF file...")
maf = pd.read_csv(
    maf_path,
    sep='\t',
    comment='#',
    low_memory=False
)

print(f"   MAF shape: {maf.shape}")
print(f"   Columns: {list(maf.columns[:20])}...")

# Sample IDs
print("\n📊 Sample IDs:")
print(f"   Unique samples: {maf['Tumor_Sample_Barcode'].nunique()}")
print(f"   First 10 samples: {list(maf['Tumor_Sample_Barcode'].head(10))}")

# Key PAAD genes
print("\n📊 Key PAAD Genes:")
key_genes = ['KRAS', 'TP53', 'SMAD4', 'CDKN2A']
for gene in key_genes:
    count = maf[maf['Hugo_Symbol'] == gene].shape[0]
    samples = maf[maf['Hugo_Symbol'] == gene]['Tumor_Sample_Barcode'].nunique()
    print(f"   {gene}: {count} mutations in {samples} samples")

# Mutation counts per sample
print("\n📊 Mutation burden:")
sample_counts = maf.groupby('Tumor_Sample_Barcode').size()
print(f"   Mean: {sample_counts.mean():.1f}")
print(f"   Median: {sample_counts.median():.1f}")
print(f"   Min: {sample_counts.min()}")
print(f"   Max: {sample_counts.max()}")

# Variant classifications
print("\n📊 Variant classifications:")
vc_counts = maf['Variant_Classification'].value_counts().head(10)
for vc, count in vc_counts.items():
    print(f"   {vc}: {count}")

# Clean sample IDs (TCGA-XX-XXXX format)
print("\n📊 Cleaning sample IDs...")
maf['sample_id'] = maf['Tumor_Sample_Barcode'].str[:12]
print(f"   Sample IDs (first 10): {list(maf['sample_id'].head(10))}")

# Create mutation status per sample
print("\n📊 Creating mutation status matrix...")
samples = maf['sample_id'].unique()
mut_status = pd.DataFrame(index=samples, columns=key_genes)

for gene in key_genes:
    gene_samples = maf[maf['Hugo_Symbol'] == gene]['sample_id'].unique()
    mut_status[gene] = mut_status.index.isin(gene_samples).astype(int)

print(f"   Mutation status shape: {mut_status.shape}")
print(f"   Mutation status (first 10 rows):")
print(mut_status.head(10))

# Save mutation status
output_path = "D:/Baashi/PAAD_Physics_Layer/Rebuild_PAAD_Continuous/S4_Deep_Validation/Data/PAAD_mutation_status.csv"
mut_status.to_csv(output_path)
print(f"\n✅ Mutation status saved to: {output_path}")

# Summary
print("\n" + "=" * 80)
print("📊 SUMMARY")
print("=" * 80)
print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  MUTATION STATUS SUMMARY                                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Total samples:            {len(samples)}                                │
│  Total mutations:          {len(maf)}                                   │
│                                                                         │
│  Gene mutation rates:                                                  │
│    KRAS:   {mut_status['KRAS'].sum()} samples ({mut_status['KRAS'].mean()*100:.1f}%)   │
│    TP53:   {mut_status['TP53'].sum()} samples ({mut_status['TP53'].mean()*100:.1f}%)   │
│    SMAD4:  {mut_status['SMAD4'].sum()} samples ({mut_status['SMAD4'].mean()*100:.1f}%) │
│    CDKN2A: {mut_status['CDKN2A'].sum()} samples ({mut_status['CDKN2A'].mean()*100:.1f}%) │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")