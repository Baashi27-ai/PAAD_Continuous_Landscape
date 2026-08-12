"""
S4.3 — META-ANALYSIS: TCGA + CPTAC
PAAD Physics Layer v2.0 — Continuous Landscape

Objective:
- Combine TCGA-PAAD and CPTAC-PDAC survival data
- Compute pooled HR for S4 (Basal-like) vs Others
- Generate forest plot

Author: Baashi
Date: 2026-08-11
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("D:/Baashi/PAAD_Physics_Layer")
CODE_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Code"
RESULTS_DIR = BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Results"

# Create directories if they don't exist
CODE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Code directory: {CODE_DIR}")
print(f"✅ Results directory: {RESULTS_DIR}")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD TCGA STATE SPACE (BASIN LABELS)
# ============================================================================

print("\n📊 STEP 1: Loading TCGA state space...")

tcga_state = pd.read_csv(
    BASE / "results" / "X0_state_space" / "PAAD_state_space_TCGA.csv"
)

print(f"   TCGA samples: {len(tcga_state)}")
print(f"   Columns: {list(tcga_state.columns)}")

# Create S4 flag
tcga_state['is_s4'] = (tcga_state['basin'] == 4).astype(int)

# Convert dots to hyphens and clean to 12 characters
tcga_state['sample_id'] = tcga_state['sample'].astype(str).str.replace('.', '-')
tcga_state['sample_id'] = tcga_state['sample_id'].str[:12]

print(f"   S4 samples: {tcga_state['is_s4'].sum()} ({tcga_state['is_s4'].mean()*100:.1f}%)")
print(f"   State sample IDs (first 5): {list(tcga_state['sample_id'].head())}")

# ============================================================================
# STEP 2: LOAD TCGA CLINICAL (SURVIVAL)
# ============================================================================

print("\n📊 STEP 2: Loading TCGA clinical data...")

# Read with skiprows=4 to get proper header
tcga_clinical = pd.read_csv(
    BASE / "data" / "raw" / "TCGA-PAAD" / "clinical_paad_tcga.txt",
    sep='\t',
    skiprows=4
)

print(f"   TCGA clinical samples: {len(tcga_clinical)}")
print(f"   Columns: {list(tcga_clinical.columns)}")

# 🔧 FIX: Clean sample IDs
tcga_clinical['sample_id'] = tcga_clinical['PATIENT_ID'].astype(str).str[:12]
print(f"   Clinical sample IDs (first 5): {list(tcga_clinical['sample_id'].head())}")

# 🔧 FIX: Check OS_MONTHS values
print(f"\n   🔍 Checking OS_MONTHS column:")
print(f"   Unique values (first 10): {list(tcga_clinical['OS_MONTHS'].head(10))}")
print(f"   Dtype: {tcga_clinical['OS_MONTHS'].dtype}")
print(f"   Null count: {tcga_clinical['OS_MONTHS'].isna().sum()}")

# 🔧 FIX: Check OS_STATUS values
print(f"\n   🔍 Checking OS_STATUS column:")
print(f"   Unique values: {tcga_clinical['OS_STATUS'].unique()}")
print(f"   Null count: {tcga_clinical['OS_STATUS'].isna().sum()}")

# Convert OS_MONTHS to numeric (coerce errors to NaN)
tcga_clinical['os_months'] = pd.to_numeric(tcga_clinical['OS_MONTHS'], errors='coerce')

# 🔧 FIX: Convert OS_STATUS to 0/1
# OS_STATUS values are like '0:LIVING' or '1:DECEASED' or '0' or '1'
tcga_clinical['os_status_raw'] = tcga_clinical['OS_STATUS'].astype(str)

# Extract the numeric part (first character)
tcga_clinical['os_status'] = tcga_clinical['os_status_raw'].str[0]
tcga_clinical['os_status'] = pd.to_numeric(tcga_clinical['os_status'], errors='coerce')

print(f"\n   🔍 After conversion:")
print(f"   os_months - Null count: {tcga_clinical['os_months'].isna().sum()}")
print(f"   os_status - Null count: {tcga_clinical['os_status'].isna().sum()}")
print(f"   os_status unique values: {tcga_clinical['os_status'].unique()}")

# Drop rows with missing survival data
tcga_clinical = tcga_clinical.dropna(subset=['os_months', 'os_status', 'sample_id'])
tcga_clinical = tcga_clinical[tcga_clinical['os_months'] > 0]

print(f"\n   TCGA clinical after cleaning: {len(tcga_clinical)} samples")

# ============================================================================
# STEP 3: MERGE TCGA BASIN + SURVIVAL
# ============================================================================

print("\n📊 STEP 3: Merging TCGA basin + survival...")

# Merge
tcga_merged = tcga_state.merge(
    tcga_clinical[['sample_id', 'os_months', 'os_status']],
    on='sample_id',
    how='inner'
)

print(f"   Matched samples: {len(tcga_merged)}")

# Drop any remaining missing
tcga_merged = tcga_merged.dropna(subset=['os_months', 'os_status'])
tcga_merged = tcga_merged[tcga_merged['os_months'] > 0]

print(f"   After cleaning: {len(tcga_merged)} samples")
print(f"   S4 samples: {tcga_merged['is_s4'].sum()} ({tcga_merged['is_s4'].mean()*100:.1f}%)")

if len(tcga_merged) == 0:
    print("   ❌ Could not match TCGA state and clinical data!")
    print("   Debug info:")
    print(f"   State samples: {len(tcga_state)}")
    print(f"   Clinical samples after cleaning: {len(tcga_clinical)}")
    print(f"   Common sample IDs: {len(set(tcga_state['sample_id']) & set(tcga_clinical['sample_id']))}")
    exit()

# ============================================================================
# STEP 4: LOAD CPTAC CLINICAL
# ============================================================================

print("\n📊 STEP 4: Loading CPTAC clinical data...")

cptac_clinical = pd.read_csv(
    BASE / "data" / "raw" / "CPTAC" / "paad_cptac_2021" / "data_clinical_patient.txt",
    sep='\t',
    skiprows=4
)

print(f"   CPTAC clinical samples: {len(cptac_clinical)}")
print(f"   Columns: {list(cptac_clinical.columns)}")

# Clean sample IDs
cptac_clinical['sample_id'] = cptac_clinical['PATIENT_ID'].astype(str).str[:12]

# Extract survival - using FOLLOW_UP_DAYS and VITAL_STATUS
cptac_clinical['os_days'] = pd.to_numeric(cptac_clinical['FOLLOW_UP_DAYS'], errors='coerce')
cptac_clinical['os_months'] = cptac_clinical['os_days'] / 30.44

# Convert status
cptac_clinical['os_status'] = cptac_clinical['VITAL_STATUS'].map({
    'DECEASED': 1,
    'deceased': 1,
    'LIVING': 0,
    'living': 0,
    'Alive': 0
})
cptac_clinical['os_status'] = pd.to_numeric(cptac_clinical['os_status'], errors='coerce')

# Drop missing
cptac_clinical = cptac_clinical.dropna(subset=['os_months', 'os_status'])
cptac_clinical = cptac_clinical[cptac_clinical['os_months'] > 0]

print(f"   After cleaning: {len(cptac_clinical)} samples")

# ============================================================================
# STEP 5: LOAD CPTAC BASIN ASSIGNMENTS
# ============================================================================

print("\n📊 STEP 5: Loading CPTAC basin assignments...")

cptac_basin_paths = [
    BASE / "results" / "External_Validation" / "cptac_basin_assignments.csv",
    BASE / "results" / "S4_validation_clean" / "cptac_basin_assignments.csv",
    BASE / "results" / "S4_validation" / "cptac_basin_assignments.csv",
    BASE / "Rebuild_PAAD_Continuous" / "S4_Deep_Validation" / "Results" / "cptac_basin_assignments.csv",
    BASE / "results" / "External_Validation" / "cptac_projected.csv",
    BASE / "results" / "S4_validation_clean" / "cptac_projected.csv",
]

cptac_basin = None
for path in cptac_basin_paths:
    if path.exists():
        cptac_basin = pd.read_csv(path)
        print(f"   Found CPTAC basins at: {path}")
        print(f"   Columns: {list(cptac_basin.columns)}")
        break

if cptac_basin is None:
    print("   ⚠️ CPTAC basin assignments not found. Looking for any CPTAC file...")
    cptac_dirs = [
        BASE / "results" / "External_Validation",
        BASE / "results" / "S4_validation_clean",
        BASE / "results" / "S4_validation",
    ]
    for dir_path in cptac_dirs:
        if dir_path.exists():
            csv_files = list(dir_path.glob("*.csv"))
            for f in csv_files:
                if 'cptac' in f.name.lower() or 'projected' in f.name.lower():
                    try:
                        df = pd.read_csv(f)
                        if 'basin' in df.columns:
                            cptac_basin = df
                            print(f"   Found CPTAC basins at: {f}")
                            break
                    except:
                        pass
            if cptac_basin is not None:
                break

if cptac_basin is not None:
    if 'sample' in cptac_basin.columns:
        cptac_sample_col = 'sample'
    elif 'sample_id' in cptac_basin.columns:
        cptac_sample_col = 'sample_id'
    elif 'PATIENT_ID' in cptac_basin.columns:
        cptac_sample_col = 'PATIENT_ID'
    else:
        cptac_sample_col = cptac_basin.columns[0]
    
    cptac_basin['sample_id'] = cptac_basin[cptac_sample_col].astype(str).str[:12]
    cptac_basin['is_s4'] = (cptac_basin['basin'] == 4).astype(int)
    
    print(f"   CPTAC basin samples: {len(cptac_basin)}")
    print(f"   S4 samples in CPTAC: {cptac_basin['is_s4'].sum()} ({cptac_basin['is_s4'].mean()*100:.1f}%)")

# ============================================================================
# STEP 6: MERGE CPTAC BASIN + SURVIVAL
# ============================================================================

print("\n📊 STEP 6: Merging CPTAC basin + survival...")

cptac_merged = None
if cptac_basin is not None:
    cptac_merged = cptac_clinical.merge(
        cptac_basin[['sample_id', 'basin', 'is_s4']],
        on='sample_id',
        how='inner'
    )
    print(f"   Matched CPTAC samples: {len(cptac_merged)}")
else:
    print("   ⚠️ CPTAC data not available. Running TCGA-only analysis.")

# ============================================================================
# STEP 7: COMPUTE HR FOR TCGA
# ============================================================================

print("\n📊 STEP 7: Computing TCGA HR (S4 vs Others)...")

from lifelines import CoxPHFitter

tcga_surv = tcga_merged[['os_months', 'os_status', 'is_s4']].copy()
tcga_surv = tcga_surv.dropna()

print(f"   TCGA survival data: {len(tcga_surv)} samples")

cph = CoxPHFitter()
cph.fit(tcga_surv, duration_col='os_months', event_col='os_status', formula='is_s4')

tcga_hr = cph.hazard_ratios_.iloc[0]
tcga_ci_lower = cph.confidence_intervals_.iloc[0, 0]
tcga_ci_upper = cph.confidence_intervals_.iloc[0, 1]
tcga_p = cph.summary['p'].iloc[0]

print(f"   TCGA HR: {tcga_hr:.3f}")
print(f"   TCGA 95% CI: [{tcga_ci_lower:.3f}, {tcga_ci_upper:.3f}]")
print(f"   TCGA p-value: {tcga_p:.6f}")

# ============================================================================
# STEP 8: COMPUTE HR FOR CPTAC
# ============================================================================

print("\n📊 STEP 8: Computing CPTAC HR (S4 vs Others)...")

has_cptac = False
if cptac_merged is not None and len(cptac_merged) > 0:
    cptac_surv = cptac_merged[['os_months', 'os_status', 'is_s4']].copy()
    cptac_surv = cptac_surv.dropna()
    
    print(f"   CPTAC survival data: {len(cptac_surv)} samples")
    
    cph = CoxPHFitter()
    cph.fit(cptac_surv, duration_col='os_months', event_col='os_status', formula='is_s4')
    
    cptac_hr = cph.hazard_ratios_.iloc[0]
    cptac_ci_lower = cph.confidence_intervals_.iloc[0, 0]
    cptac_ci_upper = cph.confidence_intervals_.iloc[0, 1]
    cptac_p = cph.summary['p'].iloc[0]
    
    print(f"   CPTAC HR: {cptac_hr:.3f}")
    print(f"   CPTAC 95% CI: [{cptac_ci_lower:.3f}, {cptac_ci_upper:.3f}]")
    print(f"   CPTAC p-value: {cptac_p:.6f}")
    
    has_cptac = True
else:
    print("   ⚠️ CPTAC data not available. Using TCGA only.")

# ============================================================================
# STEP 9: META-ANALYSIS
# ============================================================================

print("\n📊 STEP 9: Meta-analysis (Random Effects)...")

def meta_analysis_random_effects(hrs, ci_lower, ci_upper):
    log_hrs = np.log(hrs)
    variances = [(np.log(ci_upper[i]) - np.log(ci_lower[i])) / (2 * 1.96) for i in range(len(hrs))]
    variances = np.array(variances) ** 2
    
    weights_fixed = 1 / variances
    log_hr_fixed = np.sum(weights_fixed * log_hrs) / np.sum(weights_fixed)
    Q = np.sum(weights_fixed * (log_hrs - log_hr_fixed) ** 2)
    
    df = len(hrs) - 1
    tau2 = max(0, (Q - df) / (np.sum(weights_fixed) - np.sum(weights_fixed ** 2) / np.sum(weights_fixed)))
    
    weights_random = 1 / (variances + tau2)
    log_hr_random = np.sum(weights_random * log_hrs) / np.sum(weights_random)
    se_log_hr_random = np.sqrt(1 / np.sum(weights_random))
    
    pooled_hr = np.exp(log_hr_random)
    pooled_ci_lower = np.exp(log_hr_random - 1.96 * se_log_hr_random)
    pooled_ci_upper = np.exp(log_hr_random + 1.96 * se_log_hr_random)
    
    z = log_hr_random / se_log_hr_random
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    
    i2 = max(0, (Q - df) / Q) * 100
    
    return {
        'pooled_hr': pooled_hr,
        'ci_lower': pooled_ci_lower,
        'ci_upper': pooled_ci_upper,
        'p_value': p_value,
        'z_score': z,
        'q_statistic': Q,
        'i2': i2,
        'tau2': tau2,
        'df': df
    }

if has_cptac:
    hrs = [tcga_hr, cptac_hr]
    ci_lower = [tcga_ci_lower, cptac_ci_lower]
    ci_upper = [tcga_ci_upper, cptac_ci_upper]
    studies = ['TCGA-PAAD (n={})'.format(len(tcga_surv)), 'CPTAC-PDAC (n={})'.format(len(cptac_surv))]
    colors = ['#2E86AB', '#A23B72']
else:
    hrs = [tcga_hr]
    ci_lower = [tcga_ci_lower]
    ci_upper = [tcga_ci_upper]
    studies = ['TCGA-PAAD (n={})'.format(len(tcga_surv))]
    colors = ['#2E86AB']

meta_results = meta_analysis_random_effects(hrs, ci_lower, ci_upper)

print(f"\n   📊 META-ANALYSIS RESULTS:")
print(f"   Pooled HR: {meta_results['pooled_hr']:.3f}")
print(f"   95% CI: [{meta_results['ci_lower']:.3f}, {meta_results['ci_upper']:.3f}]")
print(f"   p-value: {meta_results['p_value']:.6f}")
print(f"   I²: {meta_results['i2']:.1f}%")

# ============================================================================
# STEP 10: FOREST PLOT
# ============================================================================

print("\n📊 STEP 10: Generating forest plot...")

fig, ax = plt.subplots(figsize=(10, 6))

for i, (hr, lower, upper) in enumerate(zip(hrs, ci_lower, ci_upper)):
    y = i
    ax.scatter(hr, y, color=colors[i], s=150, zorder=5, marker='D')
    ax.hlines(y, lower, upper, color=colors[i], linewidth=3, zorder=4)

pooled_hr = meta_results['pooled_hr']
pooled_lower = meta_results['ci_lower']
pooled_upper = meta_results['ci_upper']
pooled_y = len(studies) + 0.5

ax.scatter(pooled_hr, pooled_y, color='#D62828', s=200, zorder=6, marker='D')
ax.hlines(pooled_y, pooled_lower, pooled_upper, color='#D62828', linewidth=4, zorder=5)
ax.axvline(x=1, color='gray', linestyle='--', alpha=0.7, zorder=1)

ax.set_yticks(list(range(len(studies))) + [pooled_y])
ax.set_yticklabels(studies + ['Pooled (Random Effects)'])
ax.set_xlabel('Hazard Ratio (S4 vs Others)', fontsize=12, fontweight='bold')
ax.set_title('S4 (Basal-like) Survival Meta-Analysis\nTCGA-PAAD + CPTAC-PDAC', fontsize=14, fontweight='bold')
ax.set_xscale('log')
ax.set_xlim(0.5, 8)

for i, (hr, lower, upper, p) in enumerate(zip(hrs, ci_lower, ci_upper, [tcga_p] + ([cptac_p] if has_cptac else []))):
    text = f'HR = {hr:.2f}\n[{lower:.2f}, {upper:.2f}]\np = {p:.4f}'
    ax.text(hr * 1.3, i, text, va='center', fontsize=9)

text = f'HR = {pooled_hr:.2f}\n[{pooled_lower:.2f}, {pooled_upper:.2f}]\np = {meta_results["p_value"]:.4f}\nI² = {meta_results["i2"]:.1f}%'
ax.text(pooled_hr * 1.3, pooled_y, text, va='center', fontsize=10, fontweight='bold', color='#D62828')

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'S4.3_meta_analysis_forest_plot.png', dpi=300, bbox_inches='tight')
plt.savefig(RESULTS_DIR / 'S4.3_meta_analysis_forest_plot.pdf', bbox_inches='tight')
print(f"   ✅ Forest plot saved")

# ============================================================================
# STEP 11: SAVE RESULTS
# ============================================================================

print("\n📊 STEP 11: Saving results...")

if has_cptac:
    summary_data = {
        'Cohort': ['TCGA-PAAD', 'CPTAC-PDAC', 'Pooled (Random Effects)'],
        'N': [len(tcga_surv), len(cptac_surv), len(tcga_surv) + len(cptac_surv)],
        'S4_N': [tcga_surv['is_s4'].sum(), cptac_surv['is_s4'].sum(), tcga_surv['is_s4'].sum() + cptac_surv['is_s4'].sum()],
        'HR': [tcga_hr, cptac_hr, meta_results['pooled_hr']],
        'CI_Lower': [tcga_ci_lower, cptac_ci_lower, meta_results['ci_lower']],
        'CI_Upper': [tcga_ci_upper, cptac_ci_upper, meta_results['ci_upper']],
        'P_Value': [tcga_p, cptac_p, meta_results['p_value']]
    }
else:
    summary_data = {
        'Cohort': ['TCGA-PAAD'],
        'N': [len(tcga_surv)],
        'S4_N': [tcga_surv['is_s4'].sum()],
        'HR': [tcga_hr],
        'CI_Lower': [tcga_ci_lower],
        'CI_Upper': [tcga_ci_upper],
        'P_Value': [tcga_p]
    }

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv(RESULTS_DIR / 'S4.3_meta_analysis_summary.csv', index=False)

detailed_results = {
    'tcga_hr': tcga_hr,
    'tcga_ci_lower': tcga_ci_lower,
    'tcga_ci_upper': tcga_ci_upper,
    'tcga_p_value': tcga_p,
    'tcga_n': len(tcga_surv),
    'tcga_s4_n': tcga_surv['is_s4'].sum(),
}

if has_cptac:
    detailed_results.update({
        'cptac_hr': cptac_hr,
        'cptac_ci_lower': cptac_ci_lower,
        'cptac_ci_upper': cptac_ci_upper,
        'cptac_p_value': cptac_p,
        'cptac_n': len(cptac_surv),
        'cptac_s4_n': cptac_surv['is_s4'].sum(),
    })

detailed_results.update({
    'pooled_hr': meta_results['pooled_hr'],
    'pooled_ci_lower': meta_results['ci_lower'],
    'pooled_ci_upper': meta_results['ci_upper'],
    'pooled_p_value': meta_results['p_value'],
    'i2_percent': meta_results['i2'],
    'q_statistic': meta_results['q_statistic'],
})

detailed_df = pd.DataFrame([detailed_results])
detailed_df.to_csv(RESULTS_DIR / 'S4.3_meta_analysis_detailed.csv', index=False)

tcga_merged.to_csv(RESULTS_DIR / 'S4.3_tcga_survival_clean.csv', index=False)
if has_cptac:
    cptac_merged.to_csv(RESULTS_DIR / 'S4.3_cptac_survival_clean.csv', index=False)

print(f"   ✅ Results saved to: {RESULTS_DIR}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("📊 S4.3 META-ANALYSIS — FINAL SUMMARY")
print("=" * 80)

if has_cptac:
    print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  META-ANALYSIS: S4 (Basal-like) vs Others Survival                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  TCGA-PAAD (n={len(tcga_surv)}):                                         │
│    HR = {tcga_hr:.3f}  [95% CI: {tcga_ci_lower:.3f} - {tcga_ci_upper:.3f}]  p = {tcga_p:.6f} │
│                                                                         │
│  CPTAC-PDAC (n={len(cptac_surv)}):                                      │
│    HR = {cptac_hr:.3f}  [95% CI: {cptac_ci_lower:.3f} - {cptac_ci_upper:.3f}]  p = {cptac_p:.6f} │
│                                                                         │
│  POOLED (Random Effects):                                               │
│    HR = {meta_results['pooled_hr']:.3f}  [95% CI: {meta_results['ci_lower']:.3f} - {meta_results['ci_upper']:.3f}]  p = {meta_results['p_value']:.6f} │
│                                                                         │
│  Heterogeneity: I² = {meta_results['i2']:.1f}%                         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")
else:
    print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  TCGA-ONLY: S4 (Basal-like) vs Others Survival                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  TCGA-PAAD (n={len(tcga_surv)}):                                         │
│    HR = {tcga_hr:.3f}  [95% CI: {tcga_ci_lower:.3f} - {tcga_ci_upper:.3f}]  p = {tcga_p:.6f} │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
""")

print("\n✅ S4.3 META-ANALYSIS COMPLETE!")