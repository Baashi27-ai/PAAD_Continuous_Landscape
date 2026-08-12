"""
S4.6 — CLINICAL UTILITY
PAAD Physics Layer v2.0 — Continuous Landscape

Objective:
- Test if S4 adds value beyond known PAAD classifiers
- Compare: Classifier only vs Classifier + S4
- Calculate Net Reclassification Improvement (NRI)

Author: Baashi
Date: 2026-08-11
"""

import pandas as pd
import numpy as np
from pathlib import Path
from lifelines import CoxPHFitter
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Results"
S4_6_DIR = RESULTS_DIR / "S4.6_Clinical_Utility"

# Create directories
CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
S4_6_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print(f"✅ S4.6 directory: {S4_6_DIR}")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n📊 STEP 1: Loading data...")

# Load TCGA state space
tcga_state = pd.read_csv(
    BASE / "results" / "X0_state_space" / "PAAD_state_space_TCGA.csv"
)
tcga_state['sample_id'] = tcga_state['sample'].astype(str).str.replace('.', '-')
tcga_state['sample_id'] = tcga_state['sample_id'].str[:12]
tcga_state['is_s4'] = (tcga_state['basin'] == 4).astype(int)

print(f"   TCGA samples: {len(tcga_state)}")
print(f"   S4 samples: {tcga_state['is_s4'].sum()} ({tcga_state['is_s4'].mean()*100:.1f}%)")

# Load expression data
expr = pd.read_csv(
    BASE / "data" / "processed" / "PAAD_expression_symbols.csv",
    index_col=0
)
print(f"   Expression data: {expr.shape}")

# Clean expression column names
expr.columns = [c.replace('.', '-')[:12] for c in expr.columns]

# Load clinical data
clinical = pd.read_csv(
    BASE / "data" / "raw" / "TCGA-PAAD" / "clinical_paad_tcga.txt",
    sep='\t',
    skiprows=4
)
clinical['sample_id'] = clinical['PATIENT_ID'].astype(str).str[:12]
clinical['os_months'] = pd.to_numeric(clinical['OS_MONTHS'], errors='coerce')
clinical['os_status'] = clinical['OS_STATUS'].astype(str).str[0]
clinical['os_status'] = pd.to_numeric(clinical['os_status'], errors='coerce')
clinical['age'] = pd.to_numeric(clinical['AGE'], errors='coerce')
clinical['sex'] = clinical['SEX'].map({'MALE': 1, 'Female': 0, 'FEMALE': 0})

# Stage
stage_map = {
    'STAGE I': 1, 'STAGE IA': 1, 'STAGE IB': 1,
    'STAGE II': 2, 'STAGE IIA': 2, 'STAGE IIB': 2,
    'STAGE III': 3, 'STAGE IIIA': 3, 'STAGE IIIB': 3,
    'STAGE IV': 4, 'STAGE IVA': 4, 'STAGE IVB': 4
}
clinical['stage'] = clinical['AJCC_PATHOLOGIC_TUMOR_STAGE'].map(stage_map)

print(f"   Clinical data: {len(clinical)} samples")

# ============================================================================
# STEP 2: COMPUTE MOFFITT CLASSIFIER
# ============================================================================

print("\n📊 STEP 2: Computing Moffitt classifier...")

# Moffitt classifier genes (Classical vs Basal-like)
moffitt_genes = {
    'Classical': ['GATA6', 'HNF1A', 'PDX1'],
    'Basal_like': ['KRT5', 'KRT6A', 'KRT6B', 'TP63']
}

# Find available genes
available_genes = []
for subtype, genes in moffitt_genes.items():
    for gene in genes:
        if gene in expr.index:
            available_genes.append(gene)
        else:
            matches = [g for g in expr.index if gene.lower() in g.lower()]
            if matches:
                print(f"   Using {matches[0]} for {gene}")
                available_genes.append(matches[0])

available_genes = list(set(available_genes))
print(f"   Available genes: {available_genes}")

if len(available_genes) >= 4:
    moffitt_expr = expr.loc[[g for g in available_genes if g in expr.index]].T
    
    scaler = StandardScaler()
    moffitt_scaled = scaler.fit_transform(moffitt_expr.values)
    moffitt_df = pd.DataFrame(moffitt_scaled, index=moffitt_expr.index, columns=moffitt_expr.columns)
    
    classical_genes = [g for g in ['GATA6', 'HNF1A', 'PDX1'] if g in moffitt_df.columns]
    basal_genes = [g for g in ['KRT5', 'KRT6A', 'KRT6B', 'TP63'] if g in moffitt_df.columns]
    
    if classical_genes and basal_genes:
        moffitt_df['Classical_score'] = moffitt_df[classical_genes].mean(axis=1)
        moffitt_df['Basal_score'] = moffitt_df[basal_genes].mean(axis=1)
        moffitt_df['Moffitt_Classical_vs_Basal'] = moffitt_df['Classical_score'] - moffitt_df['Basal_score']
        moffitt_df['Moffitt_subtype'] = np.where(
            moffitt_df['Moffitt_Classical_vs_Basal'] > 0,
            'Classical', 'Basal_like'
        )
        
        print(f"   Moffitt classifier computed for {len(moffitt_df)} samples")
        print(f"   Classical: {(moffitt_df['Moffitt_subtype'] == 'Classical').sum()} samples")
        print(f"   Basal_like: {(moffitt_df['Moffitt_subtype'] == 'Basal_like').sum()} samples")
        
        moffitt_df = moffitt_df.reset_index()
        moffitt_df['sample_id'] = moffitt_df['index'].astype(str).str[:12]
        moffitt_df = moffitt_df.drop(columns=['index'])
    else:
        print("   ⚠️ Not enough genes for Moffitt classifier")
        moffitt_df = None
else:
    print("   ⚠️ Not enough genes for Moffitt classifier")
    moffitt_df = None

# ============================================================================
# STEP 3: COMPUTE COLLISSON CLASSIFIER
# ============================================================================

print("\n📊 STEP 3: Computing Collisson classifier...")

collisson_genes = {
    'Classical': ['PDX1', 'GATA6', 'HNF1A'],
    'Squamous': ['KRT5', 'KRT6A', 'TP63'],
    'Exocrine': ['REG1A', 'REG3A', 'REG4', 'CPA1', 'CTRB1', 'AMY2A']
}

collisson_available = []
for subtype, genes in collisson_genes.items():
    for gene in genes:
        if gene in expr.index:
            collisson_available.append(gene)
        else:
            matches = [g for g in expr.index if gene.lower() in g.lower()]
            if matches:
                collisson_available.append(matches[0])

collisson_available = list(set(collisson_available))
print(f"   Available genes: {collisson_available}")

if len(collisson_available) >= 4:
    collisson_expr = expr.loc[[g for g in collisson_available if g in expr.index]].T
    
    scaler = StandardScaler()
    collisson_scaled = scaler.fit_transform(collisson_expr.values)
    collisson_df = pd.DataFrame(collisson_scaled, index=collisson_expr.index, columns=collisson_expr.columns)
    
    classical_genes = [g for g in ['PDX1', 'GATA6', 'HNF1A'] if g in collisson_df.columns]
    squamous_genes = [g for g in ['KRT5', 'KRT6A', 'TP63'] if g in collisson_df.columns]
    exocrine_genes = [g for g in ['REG1A', 'REG3A', 'REG4', 'CPA1', 'CTRB1', 'AMY2A'] if g in collisson_df.columns]
    
    if classical_genes and squamous_genes and exocrine_genes:
        collisson_df['Classical_score'] = collisson_df[classical_genes].mean(axis=1)
        collisson_df['Squamous_score'] = collisson_df[squamous_genes].mean(axis=1)
        collisson_df['Exocrine_score'] = collisson_df[exocrine_genes].mean(axis=1)
        
        scores = collisson_df[['Classical_score', 'Squamous_score', 'Exocrine_score']]
        collisson_df['Collisson_subtype'] = scores.idxmax(axis=1).str.replace('_score', '')
        
        print(f"   Collisson classifier computed for {len(collisson_df)} samples")
        print(f"   Classical: {(collisson_df['Collisson_subtype'] == 'Classical').sum()} samples")
        print(f"   Squamous: {(collisson_df['Collisson_subtype'] == 'Squamous').sum()} samples")
        print(f"   Exocrine: {(collisson_df['Collisson_subtype'] == 'Exocrine').sum()} samples")
        
        collisson_df = collisson_df.reset_index()
        collisson_df['sample_id'] = collisson_df['index'].astype(str).str[:12]
        collisson_df = collisson_df.drop(columns=['index'])
    else:
        print("   ⚠️ Not enough genes for Collisson classifier")
        collisson_df = None
else:
    print("   ⚠️ Not enough genes for Collisson classifier")
    collisson_df = None

# ============================================================================
# STEP 4: COMPUTE BAILEY CLASSIFIER
# ============================================================================

print("\n📊 STEP 4: Computing Bailey classifier...")

bailey_genes = {
    'Classical': ['GATA6', 'HNF1A', 'PDX1', 'FOXA2'],
    'Basal_like': ['KRT5', 'KRT6A', 'TP63', 'KRT17'],
    'ADEX': ['REG1A', 'REG3A', 'REG4', 'CHGA'],
    'Exocrine': ['CPA1', 'CTRC', 'AMY2A', 'PRSS1']
}

bailey_available = []
for subtype, genes in bailey_genes.items():
    for gene in genes:
        if gene in expr.index:
            bailey_available.append(gene)
        else:
            matches = [g for g in expr.index if gene.lower() in g.lower()]
            if matches:
                bailey_available.append(matches[0])

bailey_available = list(set(bailey_available))
print(f"   Available genes: {bailey_available}")

if len(bailey_available) >= 6:
    bailey_expr = expr.loc[[g for g in bailey_available if g in expr.index]].T
    
    scaler = StandardScaler()
    bailey_scaled = scaler.fit_transform(bailey_expr.values)
    bailey_df = pd.DataFrame(bailey_scaled, index=bailey_expr.index, columns=bailey_expr.columns)
    
    classical_genes = [g for g in ['GATA6', 'HNF1A', 'PDX1', 'FOXA2'] if g in bailey_df.columns]
    basal_genes = [g for g in ['KRT5', 'KRT6A', 'TP63', 'KRT17'] if g in bailey_df.columns]
    adex_genes = [g for g in ['REG1A', 'REG3A', 'REG4', 'CHGA'] if g in bailey_df.columns]
    exocrine_genes = [g for g in ['CPA1', 'CTRC', 'AMY2A', 'PRSS1'] if g in bailey_df.columns]
    
    if classical_genes and basal_genes and adex_genes and exocrine_genes:
        bailey_df['Classical_score'] = bailey_df[classical_genes].mean(axis=1)
        bailey_df['Basal_score'] = bailey_df[basal_genes].mean(axis=1)
        bailey_df['ADEX_score'] = bailey_df[adex_genes].mean(axis=1)
        bailey_df['Exocrine_score'] = bailey_df[exocrine_genes].mean(axis=1)
        
        scores = bailey_df[['Classical_score', 'Basal_score', 'ADEX_score', 'Exocrine_score']]
        bailey_df['Bailey_subtype'] = scores.idxmax(axis=1).str.replace('_score', '')
        
        print(f"   Bailey classifier computed for {len(bailey_df)} samples")
        print(f"   Classical: {(bailey_df['Bailey_subtype'] == 'Classical').sum()} samples")
        print(f"   Basal: {(bailey_df['Bailey_subtype'] == 'Basal').sum()} samples")
        print(f"   ADEX: {(bailey_df['Bailey_subtype'] == 'ADEX').sum()} samples")
        print(f"   Exocrine: {(bailey_df['Bailey_subtype'] == 'Exocrine').sum()} samples")
        
        bailey_df = bailey_df.reset_index()
        bailey_df['sample_id'] = bailey_df['index'].astype(str).str[:12]
        bailey_df = bailey_df.drop(columns=['index'])
    else:
        print("   ⚠️ Not enough genes for Bailey classifier")
        bailey_df = None
else:
    print("   ⚠️ Not enough genes for Bailey classifier")
    bailey_df = None

# ============================================================================
# STEP 5: MERGE ALL DATA
# ============================================================================

print("\n📊 STEP 5: Merging all data...")

merged = tcga_state[['sample_id', 'is_s4', 'basin']].copy()

merged = merged.merge(
    clinical[['sample_id', 'os_months', 'os_status', 'age', 'sex', 'stage']],
    on='sample_id',
    how='inner'
)

print(f"   After clinical merge: {len(merged)} samples")

if moffitt_df is not None:
    merged = merged.merge(
        moffitt_df[['sample_id', 'Moffitt_subtype', 'Moffitt_Classical_vs_Basal']],
        on='sample_id',
        how='left'
    )
    print(f"   After Moffitt merge: {len(merged)} samples")

if collisson_df is not None:
    merged = merged.merge(
        collisson_df[['sample_id', 'Collisson_subtype']],
        on='sample_id',
        how='left'
    )
    print(f"   After Collisson merge: {len(merged)} samples")

if bailey_df is not None:
    merged = merged.merge(
        bailey_df[['sample_id', 'Bailey_subtype']],
        on='sample_id',
        how='left'
    )
    print(f"   After Bailey merge: {len(merged)} samples")

merged = merged.dropna(subset=['os_months', 'os_status'])
merged = merged[merged['os_months'] > 0]
print(f"   Final merged samples: {len(merged)}")

# ============================================================================
# STEP 6: COX MODELS AND COMPARISON
# ============================================================================

print("\n📊 STEP 6: Running Cox models...")

def run_cox_model(data, formula, model_name):
    """Run Cox regression and return model."""
    cph = CoxPHFitter(penalizer=0.001)
    cph.fit(data, duration_col='os_months', event_col='os_status', formula=formula)
    return cph

def get_lr_p_value(model1, model2):
    ll1 = model1.log_likelihood_
    ll2 = model2.log_likelihood_
    df = len(model2.params_) - len(model1.params_)
    lr_stat = -2 * (ll1 - ll2)
    p_val = 1 - stats.chi2.cdf(lr_stat, df)
    return p_val, lr_stat, df

# 🔧 FIX: Create dummy variables with drop_first=True to avoid collinearity
subtype_cols = ['Moffitt_subtype', 'Collisson_subtype', 'Bailey_subtype']
available_subtypes = [col for col in subtype_cols if col in merged.columns and not merged[col].isna().all()]

for subtype in available_subtypes:
    # Drop first category to avoid perfect collinearity
    dummies = pd.get_dummies(merged[subtype], prefix=subtype, drop_first=True)
    merged = pd.concat([merged, dummies], axis=1)

# Model 1: Moffitt only (if available)
if 'Moffitt_subtype' in merged.columns:
    moffitt_cols = [col for col in merged.columns if col.startswith('Moffitt_subtype_')]
    if moffitt_cols:
        formula1 = ' + '.join(moffitt_cols)
        formula2 = formula1 + ' + is_s4'
        
        print("\n   Moffitt Classifier:")
        cph1 = run_cox_model(merged, formula1, "Moffitt only")
        cph2 = run_cox_model(merged, formula2, "Moffitt + S4")
        
        print(f"     Moffitt only: AIC = {cph1.AIC_partial_:.2f}")
        print(f"     Moffitt + S4: AIC = {cph2.AIC_partial_:.2f}")
        
        p_val, lr_stat, df = get_lr_p_value(cph1, cph2)
        print(f"     LR Test: χ² = {lr_stat:.3f}, df = {df}, p = {p_val:.6f}")
        
        if 'is_s4' in cph2.hazard_ratios_.index:
            hr = cph2.hazard_ratios_['is_s4']
            ci_low = cph2.confidence_intervals_.loc['is_s4', '95% lower-bound']
            ci_high = cph2.confidence_intervals_.loc['is_s4', '95% upper-bound']
            p = cph2.summary.loc['is_s4', 'p']
            print(f"     S4 in Model 2: HR = {hr:.3f} [95% CI: {ci_low:.3f}-{ci_high:.3f}], p = {p:.6f}")

# Model 2: Collisson only (if available)
if 'Collisson_subtype' in merged.columns:
    collisson_cols = [col for col in merged.columns if col.startswith('Collisson_subtype_')]
    if collisson_cols:
        formula1 = ' + '.join(collisson_cols)
        formula2 = formula1 + ' + is_s4'
        
        print("\n   Collisson Classifier:")
        cph1 = run_cox_model(merged, formula1, "Collisson only")
        cph2 = run_cox_model(merged, formula2, "Collisson + S4")
        
        print(f"     Collisson only: AIC = {cph1.AIC_partial_:.2f}")
        print(f"     Collisson + S4: AIC = {cph2.AIC_partial_:.2f}")
        
        p_val, lr_stat, df = get_lr_p_value(cph1, cph2)
        print(f"     LR Test: χ² = {lr_stat:.3f}, df = {df}, p = {p_val:.6f}")

# Model 3: Bailey only (if available)
if 'Bailey_subtype' in merged.columns:
    bailey_cols = [col for col in merged.columns if col.startswith('Bailey_subtype_')]
    if bailey_cols:
        formula1 = ' + '.join(bailey_cols)
        formula2 = formula1 + ' + is_s4'
        
        print("\n   Bailey Classifier:")
        cph1 = run_cox_model(merged, formula1, "Bailey only")
        cph2 = run_cox_model(merged, formula2, "Bailey + S4")
        
        print(f"     Bailey only: AIC = {cph1.AIC_partial_:.2f}")
        print(f"     Bailey + S4: AIC = {cph2.AIC_partial_:.2f}")
        
        p_val, lr_stat, df = get_lr_p_value(cph1, cph2)
        print(f"     LR Test: χ² = {lr_stat:.3f}, df = {df}, p = {p_val:.6f}")

# ============================================================================
# STEP 7: SAVE RESULTS
# ============================================================================

print("\n📊 STEP 7: Saving results...")

merged.to_csv(S4_6_DIR / 'S4.6_merged_data.csv', index=False)
print(f"   ✅ Saved: {S4_6_DIR / 'S4.6_merged_data.csv'}")

if moffitt_df is not None:
    moffitt_df.to_csv(S4_6_DIR / 'S4.6_moffitt_classifier.csv', index=False)
    print(f"   ✅ Saved: {S4_6_DIR / 'S4.6_moffitt_classifier.csv'}")

if collisson_df is not None:
    collisson_df.to_csv(S4_6_DIR / 'S4.6_collisson_classifier.csv', index=False)
    print(f"   ✅ Saved: {S4_6_DIR / 'S4.6_collisson_classifier.csv'}")

if bailey_df is not None:
    bailey_df.to_csv(S4_6_DIR / 'S4.6_bailey_classifier.csv', index=False)
    print(f"   ✅ Saved: {S4_6_DIR / 'S4.6_bailey_classifier.csv'}")

print("\n✅ S4.6 CLINICAL UTILITY COMPLETE!")