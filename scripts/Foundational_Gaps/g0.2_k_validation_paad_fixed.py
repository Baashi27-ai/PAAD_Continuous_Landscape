"""
G0.2 — k VALIDATION (PAAD) - FIXED
Handles NaN values in fused matrix
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.utils import resample
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = "D:/Baashi/PAAD_Physics_Layer"
INPUT_FILE = os.path.join(PROJECT_ROOT, "data/processed/PAAD_fused_matrix.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "GapFixing_PAAD/Phase0_Foundational/G0.2_k_Validation/Results")

K_MIN = 2
K_MAX = 10
N_PCA = 50
N_BOOTSTRAP = 20
N_REFERENCE = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Figures"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Tables"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Logs"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Reports"), exist_ok=True)

log_file = open(os.path.join(OUTPUT_DIR, "Logs/run_log.txt"), "w", encoding='utf-8')

def log(msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    print(full_msg)
    log_file.write(full_msg + "\n")
    log_file.flush()

# ============================================================================
# STEP 1: LOAD DATA WITH NaN HANDLING
# ============================================================================

log("=" * 80)
log("G0.2 — k VALIDATION (PAAD) - FIXED")
log("=" * 80)

log(f"\n[1] Loading PAAD fused matrix...")
df = pd.read_csv(INPUT_FILE, index_col=0)
log(f"    Loaded {df.shape[0]} samples x {df.shape[1]} features")

# Check for NaN
nan_count = df.isna().sum().sum()
log(f"    NaN values: {nan_count} ({nan_count/(df.shape[0]*df.shape[1])*100:.2f}%)")

if nan_count > 0:
    log(f"    Imputing NaN values with column means...")
    imputer = SimpleImputer(strategy='mean')
    X = imputer.fit_transform(df.values)
    log(f"    NaN imputation complete")
else:
    X = df.values

sample_ids = df.index.tolist()
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

log(f"    Final shape: {X.shape}")

# ============================================================================
# STEP 2: PCA REDUCTION
# ============================================================================

log(f"\n[2] PCA reduction ({N_PCA} components)...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=N_PCA)
X_pca = pca.fit_transform(X_scaled)
log(f"    PCA shape: {X_pca.shape}")
log(f"    Explained variance: {pca.explained_variance_ratio_.sum():.4f}")

# ============================================================================
# STEP 3: ELBOW + SILHOUETTE
# ============================================================================

log("\n[3] Computing elbow and silhouette...")
k_values = list(range(K_MIN, K_MAX + 1))
inertia_values = []
silhouette_values = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_pca)
    inertia_values.append(kmeans.inertia_)
    sil = silhouette_score(X_pca, kmeans.labels_)
    silhouette_values.append(sil)
    log(f"    k={k:2d}: inertia={kmeans.inertia_:.0f}, silhouette={sil:.4f}")

# ============================================================================
# STEP 4: GAP STATISTIC
# ============================================================================

log(f"\n[4] Computing Gap Statistic ({N_REFERENCE} references)...")

def compute_gap_statistic(X, k_max, n_references=10):
    n_samples = X.shape[0]
    
    log_dispersions = []
    for k in range(1, k_max + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        log_dispersions.append(np.log(kmeans.inertia_))
    
    ref_log_dispersions = []
    for ref in range(n_references):
        print(f"        Reference {ref+1}/{n_references}...")
        X_ref = np.random.uniform(low=X.min(axis=0), high=X.max(axis=0), size=(n_samples, X.shape[1]))
        ref_dispersions = []
        for k in range(1, k_max + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_ref)
            ref_dispersions.append(np.log(kmeans.inertia_))
        ref_log_dispersions.append(ref_dispersions)
    
    ref_log_dispersions = np.array(ref_log_dispersions)
    mean_ref_log_dispersions = ref_log_dispersions.mean(axis=0)
    std_ref_log_dispersions = ref_log_dispersions.std(axis=0)
    
    gap_values = mean_ref_log_dispersions - np.array(log_dispersions)
    gap_std = std_ref_log_dispersions * np.sqrt(1 + 1/n_references)
    
    optimal_k = 1
    for k in range(1, k_max):
        if gap_values[k] >= gap_values[k+1] - gap_std[k+1]:
            optimal_k = k
            break
    
    return gap_values[1:], gap_std[1:], optimal_k

gap_values, gap_std, gap_optimal_k = compute_gap_statistic(X_pca, K_MAX, N_REFERENCE)
log(f"    Gap optimal k: {gap_optimal_k}")

# ============================================================================
# STEP 5: BOOTSTRAP STABILITY
# ============================================================================

log(f"\n[5] Computing bootstrap stability ({N_BOOTSTRAP} samples)...")

def bootstrap_stability(X, k, n_bootstrap=20):
    n_samples = X.shape[0]
    stability_scores = []
    
    for b in range(n_bootstrap):
        idx = resample(range(n_samples), n_samples=n_samples, replace=True)
        X_boot = X[idx]
        
        kmeans_orig = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_boot = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_orig.fit(X)
        kmeans_boot.fit(X_boot)
        
        centers_orig = kmeans_orig.cluster_centers_
        centers_boot = kmeans_boot.cluster_centers_
        
        cost_matrix = -np.abs(centers_orig @ centers_boot.T)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        similarity = 0
        for i, j in zip(row_ind, col_ind):
            similarity += np.abs(centers_orig[i] @ centers_boot[j])
        stability_scores.append(similarity / k)
    
    return np.mean(stability_scores), np.std(stability_scores)

stability_means = []
stability_stds = []

for k in k_values:
    mean_stab, std_stab = bootstrap_stability(X_pca, k, N_BOOTSTRAP)
    stability_means.append(mean_stab)
    stability_stds.append(std_stab)
    log(f"    k={k:2d}: stability={mean_stab:.4f} +/- {std_stab:.4f}")

# ============================================================================
# STEP 6: DETERMINE OPTIMAL k
# ============================================================================

log("\n[6] Determining optimal k...")

inertia_diff = np.diff(inertia_values)
elbow_k = k_values[np.argmin(np.abs(inertia_diff - np.mean(inertia_diff) // 2))]
silhouette_optimal_k = k_values[np.argmax(silhouette_values)]
gap_optimal_k = gap_optimal_k

stability_optimal_k = K_MAX
for i, k in enumerate(k_values):
    if stability_means[i] > 0.7:
        stability_optimal_k = k
        break

log(f"\n    Optimal k by Elbow:        {elbow_k}")
log(f"    Optimal k by Silhouette:   {silhouette_optimal_k}")
log(f"    Optimal k by Gap Statistic: {gap_optimal_k}")
log(f"    Optimal k by Bootstrap:    {stability_optimal_k}")

k_votes = [elbow_k, silhouette_optimal_k, gap_optimal_k, stability_optimal_k]
from collections import Counter
vote_counts = Counter(k_votes)
consensus_k = vote_counts.most_common(1)[0][0]

log(f"\n    CONSENSUS optimal k: {consensus_k}")

# ============================================================================
# STEP 7: SAVE RESULTS
# ============================================================================

log("\n[7] Saving results...")

summary_df = pd.DataFrame({
    'k': k_values,
    'inertia': inertia_values,
    'silhouette': silhouette_values,
    'gap_statistic': gap_values[:len(k_values)],
    'gap_std': gap_std[:len(k_values)],
    'bootstrap_stability': stability_means,
    'bootstrap_std': stability_stds
})
summary_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/k_validation_summary.csv"), index=False)

optimal_df = pd.DataFrame({
    'method': ['Elbow', 'Silhouette', 'Gap_Statistic', 'Bootstrap_Stability', 'Consensus'],
    'optimal_k': [elbow_k, silhouette_optimal_k, gap_optimal_k, stability_optimal_k, consensus_k]
})
optimal_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/optimal_k_summary.csv"), index=False)

log(f"    Results saved")

# ============================================================================
# STEP 8: GENERATE FIGURES
# ============================================================================

log("\n[8] Generating figures...")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Plot 1: Elbow
ax = axes[0,0]
ax.plot(k_values, inertia_values, 'o-', color='steelblue', linewidth=2, markersize=8)
ax.axvline(elbow_k, color='red', linestyle='--', label=f'Elbow k={elbow_k}')
ax.set_xlabel('k')
ax.set_ylabel('Inertia')
ax.set_title('Elbow Method')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Silhouette
ax = axes[0,1]
ax.plot(k_values, silhouette_values, 'o-', color='forestgreen', linewidth=2, markersize=8)
ax.axvline(silhouette_optimal_k, color='red', linestyle='--', label=f'Optimal k={silhouette_optimal_k}')
ax.set_xlabel('k')
ax.set_ylabel('Silhouette Score')
ax.set_title('Silhouette Score')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Gap Statistic
ax = axes[1,0]
gap_vals = gap_values[:len(k_values)]
gap_err = gap_std[:len(k_values)]
ax.errorbar(k_values, gap_vals, yerr=gap_err, fmt='o-', color='darkorange', linewidth=2, markersize=8)
ax.axvline(gap_optimal_k, color='red', linestyle='--', label=f'Optimal k={gap_optimal_k}')
ax.set_xlabel('k')
ax.set_ylabel('Gap Statistic')
ax.set_title('Gap Statistic')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 4: Bootstrap Stability
ax = axes[1,1]
ax.errorbar(k_values, stability_means, yerr=stability_stds, fmt='o-', color='purple', linewidth=2, markersize=8)
ax.axvline(stability_optimal_k, color='red', linestyle='--', label=f'Optimal k={stability_optimal_k}')
ax.axhline(0.7, color='gray', linestyle=':', label='Threshold (0.7)')
ax.set_xlabel('k')
ax.set_ylabel('Bootstrap Stability')
ax.set_title('Bootstrap Stability')
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle(f'PAAD k Validation | Consensus k = {consensus_k}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/k_validation_combined.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Figure saved")

# ============================================================================
# STEP 9: GENERATE REPORT
# ============================================================================

log("\n[9] Generating report...")

with open(os.path.join(OUTPUT_DIR, "Reports/k_validation_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("G0.2 — k VALIDATION REPORT (PAAD) - FIXED\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Samples: {X_pca.shape[0]}\n")
    f.write(f"NaN values handled: {nan_count} imputed\n")
    f.write(f"k range: {K_MIN} to {K_MAX}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("OPTIMAL k BY EACH METHOD\n")
    f.write("-" * 80 + "\n")
    f.write(f"Elbow Method:          k = {elbow_k}\n")
    f.write(f"Silhouette Score:      k = {silhouette_optimal_k}\n")
    f.write(f"Gap Statistic:         k = {gap_optimal_k}\n")
    f.write(f"Bootstrap Stability:   k = {stability_optimal_k}\n")
    f.write(f"CONSENSUS:             k = {consensus_k}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("CROSS-CANCER COMPARISON\n")
    f.write("-" * 80 + "\n")
    f.write(f"TNBC consensus k: 2\n")
    f.write(f"LUAD consensus k: 2\n")
    f.write(f"PAAD consensus k: {consensus_k}\n")
    if consensus_k == 6:
        f.write("✅ PAAD matches your original k=6! PAAD may have REAL discrete basins.\n")
    elif consensus_k == 2:
        f.write("✅ PAAD matches TNBC/LUAD (k=2). PAAD is CONTINUOUS.\n")
    else:
        f.write(f"⚠️ PAAD optimal k = {consensus_k} (different from TNBC/LUAD).\n")

log(f"    Report saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

log("\n" + "=" * 80)
log("G0.2 — k VALIDATION COMPLETE (PAAD) - FIXED")
log("=" * 80)
log(f"\nCONSENSUS OPTIMAL k: {consensus_k}")
log(f"\nResults saved to: {OUTPUT_DIR}")

log_file.close()
print(f"\n[OK] G0.2 PAAD COMPLETE! Consensus k = {consensus_k}")

# ============================================================================
# END
# ============================================================================