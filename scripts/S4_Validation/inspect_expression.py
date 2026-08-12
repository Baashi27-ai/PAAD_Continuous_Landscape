"""
Inspect PAAD Expression Data for Marker Genes
S4.5 — Subtype Validation
"""

import pandas as pd
from pathlib import Path

BASE = Path("D:/Baashi/PAAD_Physics_Layer")

print("=" * 80)
print("🔍 INSPECTING PAAD EXPRESSION DATA")
print("=" * 80)

# Load expression data
expr_path = BASE / "data" / "processed" / "PAAD_expression_symbols.csv"
expr = pd.read_csv(expr_path, index_col=0)

print(f"\n📊 Expression data shape: {expr.shape}")
print(f"   Samples: {expr.shape[1]}")
print(f"   Genes: {expr.shape[0]}")

# Show first few genes
print(f"\n📊 First 10 genes: {list(expr.index[:10])}")

# Check marker genes
markers = ["TP63", "KRT5", "KRT6A", "KRT6B", "CD44", "GATA6", "HNF1A", "PDX1"]

print(f"\n📊 Checking marker genes:")
found_markers = []
for marker in markers:
    if marker in expr.index:
        print(f"   ✅ {marker} found")
        found_markers.append(marker)
    else:
        print(f"   ❌ {marker} NOT found")
        
        # Try case-insensitive
        matches = [g for g in expr.index if marker.lower() in g.lower()]
        if matches:
            print(f"      Did you mean: {matches[:3]}")

print(f"\n   Found: {len(found_markers)} / {len(markers)} markers")

# Check alternative marker genes (from literature)
alt_markers = {
    "Basal-like": ["TP63", "KRT5", "KRT6A", "KRT6B", "CD44", "KRT14", "KRT17"],
    "Classical": ["GATA6", "HNF1A", "PDX1", "HNF4A", "FOXA2", "SOX9"],
    "ADEX": ["REG1A", "REG3A", "REG4", "CHGA", "SYCP2", "BHLHA15"],
    "Exocrine": ["CTRC", "CPA1", "CPA2", "AMY2A", "AMY2B", "PRSS1"]
}

print(f"\n📊 Alternative marker genes:")
for subtype, genes in alt_markers.items():
    found = [g for g in genes if g in expr.index]
    missing = [g for g in genes if g not in expr.index]
    print(f"   {subtype}: {len(found)}/{len(genes)} found")
    if found:
        print(f"      Found: {found}")
    if missing:
        print(f"      Missing: {missing[:3]}...")

# Check if we have marker genes from PAAD literature
print(f"\n📊 PAAD-specific markers:")
paad_markers = ["MUC1", "MUC4", "MUC5AC", "MUC16", "CEACAM5", "CEACAM6", 
                "S100A4", "S100A6", "S100A10", "S100A16", "CDH1", "CDH2", "VIM"]
found = [g for g in paad_markers if g in expr.index]
print(f"   Found: {len(found)}/{len(paad_markers)}")
if found:
    print(f"      {found}")

# Save marker expression data if available
if found_markers:
    marker_expr = expr.loc[found_markers].T
    output_path = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Data" / "PAAD_marker_expression.csv"
    marker_expr.to_csv(output_path)
    print(f"\n✅ Marker expression saved to: {output_path}")
else:
    print("\n⚠️ No marker genes found. Need to download additional data.")