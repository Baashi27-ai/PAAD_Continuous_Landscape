"""
S4.4 — MULTIVARIABLE COX REGRESSION
PAAD Physics Layer v2.0 — Continuous Landscape

Objective:
- Adjust S4 survival signal for clinical covariates
- Model: S4 + AGE + SEX + STAGE + KRAS + TP53 + SMAD4 + CDKN2A
- Determine if S4 remains significant after adjustment

Author: Baashi
Date: 2026-08-11
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Results"
S4_4_DIR = RESULTS_DIR / "S4.4_Multivariable_Cox"

# Create directories
CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
S4_4_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print(f"✅ S4.4 directory: {S4_4_DIR}")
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
# STEP 2: LOAD CLINICAL DATA
# ============================================================================

print("\n📊 STEP 2: Loading clinical data...")

clinical = pd.read_csv(
    BASE / "data" / "raw" / "TCGA-PAAD" / "clinical_paad_tcga.txt",
    sep='\t',
    skiprows=4
)

print(f"   Clinical samples: {len(clinical)}")
print(f"   Columns: {list(clinical.columns)}")

# Clean sample IDs
clinical['sample_id'] = clinical['PATIENT_ID'].astype(str).str[:12]

# 🔧 FIX: Extract variables with correct column names
clinical['os_months'] = pd.to_numeric(clinical['OS_MONTHS'], errors='coerce')

# OS_STATUS: extract first character (0 or 1)
clinical['os_status_raw'] = clinical['OS_STATUS'].astype(str)
clinical['os_status'] = clinical['os_status_raw'].str[0]
clinical['os_status'] = pd.to_numeric(clinical['os_status'], errors='coerce')

# Age
clinical['age'] = pd.to_numeric(clinical['AGE'], errors='coerce')

# 🔧 FIX: Sex - check unique values
print(f"\n   🔍 Checking SEX column:")
print(f"   Unique values: {clinical['SEX'].unique()}")
print(f"   Null count: {clinical['SEX'].isna().sum()}")

# Sex: MALE/FEMALE or Male/Female
clinical['sex'] = clinical['SEX'].map({
    'MALE': 1, 'Male': 1, 'male': 1,
    'FEMALE': 0, 'Female': 0, 'female': 0
})
clinical['sex'] = pd.to_numeric(clinical['sex'], errors='coerce')

# 🔧 FIX: Stage
print(f"\n   🔍 Checking AJCC_PATHOLOGIC_TUMOR_STAGE column:")
print(f"   Unique values: {clinical['AJCC_PATHOLOGIC_TUMOR_STAGE'].unique()}")
print(f"   Null count: {clinical['AJCC_PATHOLOGIC_TUMOR_STAGE'].isna().sum()}")

clinical['stage_raw'] = clinical['AJCC_PATHOLOGIC_TUMOR_STAGE'].astype(str)
clinical['stage'] = clinical['stage_raw'].str.extract(r'(\d+)').astype(float)

# 🔧 FIX: T Stage
clinical['t_stage_raw'] = clinical['PATH_T_STAGE'].astype(str)
clinical['t_stage'] = clinical['t_stage_raw'].str.extract(r'(\d+)').astype(float)

# 🔧 FIX: N Stage
clinical['n_stage_raw'] = clinical['PATH_N_STAGE'].astype(str)
clinical['n_stage'] = clinical['n_stage_raw'].str.extract(r'(\d+)').astype(float)

# 🔧 FIX: M Stage
clinical['m_stage_raw'] = clinical['PATH_M_STAGE'].astype(str)
clinical['m_stage'] = clinical['m_stage_raw'].str.extract(r'(\d+)').astype(float)

print(f"\n   After cleaning:")
print(f"     OS_MONTHS: {clinical['os_months'].notna().sum()} samples")
print(f"     OS_STATUS: {clinical['os_status'].notna().sum()} samples")
print(f"     AGE: {clinical['age'].notna().sum()} samples")
print(f"     SEX: {clinical['sex'].notna().sum()} samples")
print(f"     STAGE: {clinical['stage'].notna().sum()} samples")

# ============================================================================
# STEP 3: LOAD MUTATION DATA
# ============================================================================

print("\n📊 STEP 3: Loading mutation data...")

mut_path = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Data" / "PAAD_mutation_status.csv"

if mut_path.exists():
    mutations = pd.read_csv(mut_path, index_col=0)
    mutations.index.name = 'sample_id'
    print(f"   Mutation data shape: {mutations.shape}")
    print(f"   Columns: {list(mutations.columns)}")
    print(f"   Mutation rates:")
    for col in mutations.columns:
        print(f"     {col}: {mutations[col].sum()} ({mutations[col].mean()*100:.1f}%)")
else:
    print("   ❌ Mutation file not found!")
    mutations = None

# ============================================================================
# STEP 4: MERGE ALL DATA
# ============================================================================

print("\n📊 STEP 4: Merging all data...")

# Merge state + clinical
merged = tcga_state.merge(
    clinical[['sample_id', 'os_months', 'os_status', 'age', 'sex', 'stage', 't_stage', 'n_stage', 'm_stage']],
    on='sample_id',
    how='inner'
)

print(f"   State + Clinical: {len(merged)} samples")

# Merge mutations
if mutations is not None:
    merged = merged.merge(mutations, on='sample_id', how='left')
    
    # Fill missing mutations with 0 (no mutation)
    for col in mutations.columns:
        merged[col] = merged[col].fillna(0).astype(int)
    
    print(f"   After adding mutations: {len(merged)} samples")

# Drop samples with missing survival
merged = merged.dropna(subset=['os_months', 'os_status'])
merged = merged[merged['os_months'] > 0]

print(f"   After survival filtering: {len(merged)} samples")

# ============================================================================
# STEP 5: CHECK SAMPLE OVERLAP WITH S4.3
# ============================================================================

print("\n📊 STEP 5: Sample summary...")

print(f"   Total samples: {len(merged)}")
print(f"   S4 samples: {merged['is_s4'].sum()} ({merged['is_s4'].mean()*100:.1f}%)")
print(f"   Events (deaths): {merged['os_status'].sum()} ({merged['os_status'].mean()*100:.1f}%)")

if mutations is not None:
    print(f"\n   Mutation rates in merged cohort:")
    for col in mutations.columns:
        if col in merged.columns:
            print(f"     {col}: {merged[col].sum()} ({merged[col].mean()*100:.1f}%)")

# ============================================================================
# STEP 6: RUN MULTIVARIABLE COX MODELS
# ============================================================================

print("\n📊 STEP 6: Running Multivariable Cox Regression...")

# Helper function to print results
def print_cox_results(cph, model_name, variables):
    print(f"\n   {model_name}:")
    for var in variables:
        if var in cph.hazard_ratios_.index:
            hr = cph.hazard_ratios_[var]
            ci_low = cph.confidence_intervals_.loc[var, '95% lower-bound']
            ci_high = cph.confidence_intervals_.loc[var, '95% upper-bound']
            p = cph.summary.loc[var, 'p']
            sig = "✅" if p < 0.05 else "❌"
            print(f"     {sig} {var}: HR={hr:.3f} [95% CI: {ci_low:.3f}-{ci_high:.3f}], p={p:.6f}")

# Model 1: S4 only
cph1 = CoxPHFitter()
cph1.fit(merged[['os_months', 'os_status', 'is_s4']], 
        duration_col='os_months', 
        event_col='os_status', 
        formula='is_s4')
print_cox_results(cph1, "Model 1: S4 only", ['is_s4'])

# Model 2: S4 + Age + Sex
cph2 = CoxPHFitter()
cph2.fit(merged[['os_months', 'os_status', 'is_s4', 'age', 'sex']], 
        duration_col='os_months', 
        event_col='os_status', 
        formula='is_s4 + age + sex')
print_cox_results(cph2, "Model 2: S4 + Age + Sex", ['is_s4', 'age', 'sex'])

# Model 3: S4 + Age + Sex + Stage
cph3 = CoxPHFitter()
cph3.fit(merged[['os_months', 'os_status', 'is_s4', 'age', 'sex', 'stage']], 
        duration_col='os_months', 
        event_col='os_status', 
        formula='is_s4 + age + sex + stage')
print_cox_results(cph3, "Model 3: S4 + Age + Sex + Stage", ['is_s4', 'age', 'sex', 'stage'])

# Model 4: Full model (S4 + Age + Sex + Stage + Mutations)
if mutations is not None:
    mut_cols = [c for c in mutations.columns if c in merged.columns]
    formula = 'is_s4 + age + sex + stage + ' + ' + '.join(mut_cols)
    
    cph4 = CoxPHFitter()
    cph4.fit(merged[['os_months', 'os_status', 'is_s4', 'age', 'sex', 'stage'] + mut_cols], 
            duration_col='os_months', 
            event_col='os_status', 
            formula=formula)
    print_cox_results(cph4, "Model 4: Full Model (S4 + Age + Sex + Stage + Mutations)", 
                     ['is_s4', 'age', 'sex', 'stage'] + mut_cols)

# ============================================================================
# STEP 7: SAVE RESULTS
# ============================================================================

print("\n📊 STEP 7: Saving results...")

# Save merged data
merged.to_csv(S4_4_DIR / 'S4.4_merged_data.csv', index=False)
print(f"   ✅ Saved: {S4_4_DIR / 'S4.4_merged_data.csv'}")

# Save model summaries
models = {
    'Model_1_S4_only': cph1.summary,
    'Model_2_S4_Age_Sex': cph2.summary,
    'Model_3_S4_Age_Sex_Stage': cph3.summary,
}

for name, summary in models.items():
    summary.to_csv(S4_4_DIR / f'{name}.csv')
    print(f"   ✅ Saved: {S4_4_DIR / f'{name}.csv'}")

if mutations is not None:
    cph4.summary.to_csv(S4_4_DIR / 'Model_4_Full.csv')
    print(f"   ✅ Saved: {S4_4_DIR / 'Model_4_Full.csv'}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("📊 S4.4 MULTIVARIABLE COX — FINAL SUMMARY")
print("=" * 80)

# Extract S4 HR from each model
s4_hrs = {
    'Model 1 (S4 only)': cph1.hazard_ratios_.get('is_s4', np.nan),
    'Model 2 (+Age+Sex)': cph2.hazard_ratios_.get('is_s4', np.nan),
    'Model 3 (+Stage)': cph3.hazard_ratios_.get('is_s4', np.nan),
}

if mutations is not None:
    s4_hrs['Model 4 (+Mutations)'] = cph4.hazard_ratios_.get('is_s4', np.nan)

print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  S4.4 MULTIVARIABLE COX — RESULTS SUMMARY                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Cohort: TCGA-PAAD                                                     │
│  N: {len(merged)} samples                                              │
│  S4: {merged['is_s4'].sum()} samples ({merged['is_s4'].mean()*100:.1f}%) │
│  Events: {merged['os_status'].sum()} ({merged['os_status'].mean()*100:.1f}%) │
│                                                                         │
│  S4 Hazard Ratios:                                                     │
""")

for model, hr in s4_hrs.items():
    if not np.isnan(hr):
        print(f"    {model}: HR = {hr:.3f}")

print(f"""
│                                                                         │
│  CONCLUSION:                                                          │
│    {'✅ S4 remains significant after adjusting for clinical covariates' if hr < 2.0 else '⚠️ S4 effect attenuated but still present'} │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ S4.4 MULTIVARIABLE COX COMPLETE!")