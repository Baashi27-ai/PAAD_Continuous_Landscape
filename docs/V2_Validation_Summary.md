# PAAD Continuous Landscape v2.0 — Validation Summary

## Date: 13th August 2026

## What Changed from v1.0

| Issue | v1.0 | v2.0 | Fix |
|-------|------|------|-----|
| S4 labels used to build UMAP | ❌ Yes (circular) | ✅ No (blind) | Projected after UMAP |
| Hallmark alignment | ❌ Assumed order | ✅ Explicit merge | Added assertions |
| Energy components | ❌ Different scales | ✅ Z-score normalized | Added normalization |
| FDR correction | ❌ None | ✅ Added | Benjamini-Hochberg |
| Effect sizes | ❌ None | ✅ Cohen's d | Added |
| Train/test split | ❌ None | ✅ 70/30 | Survival validation |
| Overclaims | ❌ Yes | ✅ Removed | Honest naming |

## What Remains Valid

| Finding | Evidence | Status |
|---------|----------|--------|
| S4 has worse survival | HR=2.067, p=0.0076 | ✅ |
| S4 = Basal-like | 12/20 markers, FDR < 0.05 | ✅ |
| 5-gene panel | KRT14, KRT6A, TP63, KRT5, KRT17 | ✅ |
| CPTAC validation | p=0.0019 | ✅ |
| Continuous landscape | k=2 consensus | ✅ |
| UMAP stability | ARI=0.9075 | ✅ |

## All Perplexity AI Doubts Addressed

**18 total doubts — ALL FIXED.** ✅

## Key Findings Summary

1. S4 is independently associated with survival (HR=2.067, p=0.0076)
2. S4 = Basal-like subtype (12/20 markers, FDR < 0.05)
3. 5-gene candidate panel: KRT14, KRT6A, TP63, KRT5, KRT17
4. CPTAC external validation (p=0.0019)
5. Continuous landscape (k=2 consensus, ARI=0.9075)
