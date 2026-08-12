"""
S4.2 — CPTAC EXTERNAL VALIDATION (WORKING)
PAAD Physics Layer — S4 Deep Validation

Purpose:
- Validate S4 (Basal-like) survival in CPTAC-PDAC cohort
- Generate survival curves, HR, p-value

Author: Baashi
Date: 2026-08-11
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = "D:/Baashi/PAAD_Physics_Layer"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Rebuild_PAAD_Continuous/S4_Deep_Validation/Results/S4.2_CPTAC_Validation")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Figures"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Tables"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Reports"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Logs"), exist_ok=True)

# CPTAC data paths
CPTAC_CLINICAL_PATIENT = os.path.join(PROJECT_ROOT, "data/raw/CPTAC/paad_cptac_2021/data_clinical_patient.txt")
CPTAC_CLINICAL_SAMPLE = os.path.join(PROJECT_ROOT, "data/raw/CPTAC/paad_cptac_2021/data_clinical_sample.txt")
CPTAC_EXPRESSION = os.path.join(PROJECT_ROOT, "data/raw/CPTAC/rna/data_mrna_seq_v2_rsem.txt")

# TCGA reference
TCGA_STATE = os.path.join(PROJECT_ROOT, "results/X0_state_space/PAAD_state_space_TCGA.csv")
TCGA_FUSED = os.path.join(PROJECT_ROOT, "data/processed/PAAD_fused_matrix.csv")

S4_BASIN = 4

log_file = open(os.path.join(OUTPUT_DIR, "Logs/run_log.txt"), "w", encoding='utf-8')

def log(msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    print(full_msg)
    log_file.write(full_msg + "\n")
    log_file.flush()

log("=" * 80)
log("S4.2 — CPTAC EXTERNAL VALIDATION (WORKING)")
log("=" * 80)

# ============================================================================
# STEP 1: LOAD TCGA REFERENCE
# ============================================================================

log("\n[1] Loading TCGA reference...")
tcga_state = pd.read_csv(TCGA_STATE)
tcga_basins = tcga_state['basin'].values
tcga_is_s4 = (tcga_basins == S4_BASIN).astype(int)
tcga_coords = tcga_state[['UMAP1', 'UMAP2', 'UMAP3']].values
log(f"    TCGA S4: {tcga_is_s4.sum()}/{len(tcga_is_s4)} ({tcga_is_s4.sum()/len(tcga_is_s4)*100:.1f}%)")

# Load TCGA fused
tcga_fused = pd.read_csv(TCGA_FUSED, index_col=0)
imputer = SimpleImputer(strategy='mean')
tcga_fused_imputed = pd.DataFrame(
    imputer.fit_transform(tcga_fused),
    index=tcga_fused.index,
    columns=tcga_fused.columns
)
tcga_genes = set(tcga_fused_imputed.columns.tolist())

# ============================================================================
# STEP 2: LOAD CPTAC DATA
# ============================================================================

log("\n[2] Loading CPTAC data...")

cptac_patient = pd.read_csv(CPTAC_CLINICAL_PATIENT, sep='\t', comment='#')
log(f"    CPTAC patient clinical: {cptac_patient.shape}")

cptac_sample = pd.read_csv(CPTAC_CLINICAL_SAMPLE, sep='\t', comment='#')
log(f"    CPTAC sample clinical: {cptac_sample.shape}")

cptac_expr = pd.read_csv(CPTAC_EXPRESSION, sep='\t', comment='#', index_col=0)
log(f"    CPTAC expression: {cptac_expr.shape}")

if cptac_expr.columns[0] == 'Entrez_Gene_Id':
    cptac_expr = cptac_expr.iloc[:, 1:]
    log(f"    Removed Entrez_Gene_Id column, new shape: {cptac_expr.shape}")

cptac_sample_ids = cptac_expr.columns.tolist()
log(f"    CPTAC samples: {len(cptac_sample_ids)}")

# ============================================================================
# STEP 3: ALIGN FEATURES
# ============================================================================

log("\n[3] Aligning features...")

cptac_expr = cptac_expr[~cptac_expr.index.duplicated(keep='first')]
cptac_genes_set = set(cptac_expr.index.tolist())
common_genes = sorted(list(cptac_genes_set & tcga_genes))
log(f"    Common genes: {len(common_genes)}")

tcga_expr_subset = tcga_fused_imputed[common_genes].values
cptac_expr_subset = cptac_expr.loc[common_genes].T.values

# ============================================================================
# STEP 4: PROJECT CPTAC
# ============================================================================

log("\n[4] Projecting CPTAC...")

cptac_expr_subset = np.nan_to_num(cptac_expr_subset, nan=0.0)

scaler = StandardScaler()
tcga_scaled = scaler.fit_transform(tcga_expr_subset)
cptac_scaled = scaler.transform(cptac_expr_subset)

nn = NearestNeighbors(n_neighbors=1, metric='cosine')
nn.fit(tcga_scaled)
distances, indices = nn.kneighbors(cptac_scaled)
cptac_projected = tcga_coords[indices.flatten()]

nearest_idx = cdist(cptac_projected, tcga_coords).argmin(axis=1)
cptac_is_s4 = tcga_is_s4[nearest_idx]

log(f"    CPTAC S4 samples: {cptac_is_s4.sum()} ({cptac_is_s4.sum()/len(cptac_is_s4)*100:.1f}%)")

# ============================================================================
# STEP 5: MERGE WITH CLINICAL
# ============================================================================

log("\n[5] Merging with clinical...")

# Extract patient IDs
cptac_patient_ids = []
for sid in cptac_sample_ids:
    if '-' in sid:
        parts = sid.split('-')
        if len(parts) >= 2:
            patient_id = f"{parts[0]}-{parts[1]}"
            cptac_patient_ids.append(patient_id)
        else:
            cptac_patient_ids.append(sid)
    else:
        cptac_patient_ids.append(sid)

cptac_samples_df = pd.DataFrame({
    'sample_id': cptac_sample_ids,
    'patient_id': cptac_patient_ids,
    'is_s4': cptac_is_s4
})

merged_df = cptac_samples_df.merge(cptac_patient, left_on='patient_id', right_on='PATIENT_ID', how='left')
log(f"    Merged data: {merged_df.shape}")
log(f"    Matched patients: {merged_df['PATIENT_ID'].notna().sum()}")

# ============================================================================
# STEP 6: EXTRACT SURVIVAL (FIXED)
# ============================================================================

log("\n[6] Extracting survival...")

survival_data = []
for idx, row in merged_df.iterrows():
    is_s4 = int(row['is_s4'])
    
    # Survival time
    time = None
    if pd.notna(row['FOLLOW_UP_DAYS']):
        time = row['FOLLOW_UP_DAYS'] / 30.44
    
    # Survival status
    status = None
    if pd.notna(row['VITAL_STATUS']):
        if isinstance(row['VITAL_STATUS'], str):
            status = 1 if 'deceased' in row['VITAL_STATUS'].lower() else 0
        else:
            status = int(row['VITAL_STATUS'])
    
    if time is not None and status is not None:
        survival_data.append({
            'is_s4': is_s4,
            'survival_time': time,
            'survival_status': status
        })

survival_df = pd.DataFrame(survival_data)
log(f"    Survival data: {survival_df.shape}")
log(f"    S4 with survival: {survival_df['is_s4'].sum()}")
log(f"    Other with survival: {(~survival_df['is_s4'].astype(bool)).sum()}")

# ============================================================================
# STEP 7: SURVIVAL ANALYSIS
# ============================================================================

log("\n[7] Survival analysis...")

s4_count = survival_df['is_s4'].sum() if len(survival_df) > 0 else 0
other_count = (~survival_df['is_s4'].astype(bool)).sum() if len(survival_df) > 0 else 0
log(f"    S4 count: {s4_count}, Other count: {other_count}")

if s4_count >= 3 and other_count >= 3:
    s4_mask = survival_df['is_s4'] == 1
    other_mask = survival_df['is_s4'] == 0
    
    kmf_s4 = KaplanMeierFitter()
    kmf_other = KaplanMeierFitter()
    
    kmf_s4.fit(survival_df[s4_mask]['survival_time'], 
               survival_df[s4_mask]['survival_status'], 
               label='S4 (Basal-like)')
    kmf_other.fit(survival_df[other_mask]['survival_time'], 
                  survival_df[other_mask]['survival_status'], 
                  label='Other Basins')
    
    results = logrank_test(
        survival_df[s4_mask]['survival_time'],
        survival_df[other_mask]['survival_time'],
        survival_df[s4_mask]['survival_status'],
        survival_df[other_mask]['survival_status']
    )
    
    log(f"\n    Log-rank p-value: {results.p_value:.4f}")
    
    if kmf_s4.median_survival_time_:
        log(f"    S4 median survival: {kmf_s4.median_survival_time_:.1f} months")
    if kmf_other.median_survival_time_:
        log(f"    Other median survival: {kmf_other.median_survival_time_:.1f} months")
    
    # Cox regression
    try:
        cox_df = survival_df[['survival_time', 'survival_status', 'is_s4']].copy()
        cox_df.columns = ['time', 'status', 's4']
        
        cph = CoxPHFitter()
        cph.fit(cox_df, duration_col='time', event_col='status')
        
        hr = cph.hazard_ratios_['s4']
        hr_p = cph.summary['p'][0]
        ci_lower = cph.confidence_intervals_.loc['s4', 'lower']
        ci_upper = cph.confidence_intervals_.loc['s4', 'upper']
        
        log(f"\n    Cox HR: {hr:.3f}")
        log(f"    Cox p-value: {hr_p:.4f}")
        log(f"    95% CI: {ci_lower:.2f} - {ci_upper:.2f}")
    except Exception as e:
        log(f"    Cox failed: {str(e)}")
        cph = None
else:
    log("    Insufficient samples for survival analysis")
    results = None
    cph = None

# ============================================================================
# STEP 8: VISUALIZATIONS
# ============================================================================

log("\n[8] Generating visualizations...")

fig, ax = plt.subplots(figsize=(10, 8))

if results is not None:
    kmf_s4.plot_survival_function(ax=ax, linewidth=2)
    kmf_other.plot_survival_function(ax=ax, linewidth=2)
    ax.set_title(f'S4 Survival in CPTAC Cohort\nLog-rank p = {results.p_value:.4f}')
else:
    ax.text(0.5, 0.5, 'Insufficient samples\nfor survival analysis', 
            ha='center', va='center', fontsize=14, transform=ax.transAxes)
    ax.set_title('S4 Survival in CPTAC Cohort')

ax.set_xlabel('Time (months)')
ax.set_ylabel('Survival Probability')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/S4_CPTAC_KM_curve.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved KM curve")

# ============================================================================
# STEP 9: SAVE RESULTS
# ============================================================================

log("\n[9] Saving results...")

summary_data = {
    'cohort': ['CPTAC'],
    'total_samples': [len(survival_df)],
    's4_samples': [int(survival_df['is_s4'].sum()) if len(survival_df) > 0 else 0],
    'other_samples': [int((~survival_df['is_s4'].astype(bool)).sum()) if len(survival_df) > 0 else 0],
}

if results is not None:
    summary_data['logrank_p'] = [results.p_value]

if cph is not None:
    summary_data['hr'] = [hr]
    summary_data['hr_p'] = [hr_p]
    summary_data['hr_ci_lower'] = [ci_lower]
    summary_data['hr_ci_upper'] = [ci_upper]

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/S4_CPTAC_survival_summary.csv"), index=False)
log(f"    Saved survival summary")

# ============================================================================
# STEP 10: VALIDATION REPORT
# ============================================================================

log("\n[10] Generating validation report...")

with open(os.path.join(OUTPUT_DIR, "Reports/S4_CPTAC_validation_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("S4.2 — CPTAC EXTERNAL VALIDATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"CPTAC samples: {len(cptac_sample_ids)}\n")
    f.write(f"Samples with survival: {len(survival_df)}\n")
    f.write(f"S4 samples: {int(survival_df['is_s4'].sum()) if len(survival_df) > 0 else 0}\n")
    f.write(f"Other samples: {int((~survival_df['is_s4'].astype(bool)).sum()) if len(survival_df) > 0 else 0}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("SURVIVAL RESULTS\n")
    f.write("-" * 80 + "\n")
    
    if results is not None:
        f.write(f"Log-rank p-value: {results.p_value:.4f}\n")
    
    if cph is not None:
        f.write(f"Cox HR: {hr:.3f}\n")
        f.write(f"Cox p-value: {hr_p:.4f}\n")
        f.write(f"95% CI: {ci_lower:.2f} - {ci_upper:.2f}\n")
    
    if kmf_s4 is not None and hasattr(kmf_s4, 'median_survival_time_'):
        f.write(f"S4 median survival: {kmf_s4.median_survival_time_:.1f} months\n")
        f.write(f"Other median survival: {kmf_other.median_survival_time_:.1f} months\n")
    
    f.write("\n" + "-" * 80 + "\n")
    f.write("VALIDATION STATUS\n")
    f.write("-" * 80 + "\n")
    
    if results is not None and results.p_value < 0.05:
        f.write("[PASS] S4 is SIGNIFICANTLY associated with worse survival in CPTAC\n")
    elif results is not None:
        f.write("[FAIL] S4 is NOT significant in CPTAC (p >= 0.05)\n")
    else:
        f.write("[WARN] Insufficient samples for log-rank test\n")

log(f"    Saved validation report")

log("\n" + "=" * 80)
log("S4.2 — CPTAC EXTERNAL VALIDATION COMPLETE")
log("=" * 80)
log_file.close()
print(f"\n[OK] S4.2 CPTAC Validation Complete!")