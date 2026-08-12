"""
G0.1 — UMAP STABILITY VALIDATION (PAAD)
PAAD Physics Layer — Gap Fixing

Purpose:
- Run UMAP 20 times with different random seeds on PAAD fused matrix
- Measure consistency of attractor assignments using Adjusted Rand Index (ARI)
- Determine if landscape is stable or artifact

Author: Baashi
Date: 2026-08-11
Input:  D:/Baashi/PAAD_Physics_Layer/data/processed/PAAD_fused_matrix.csv
Output: D:/Baashi/PAAD_Physics_Layer/GapFixing_PAAD/Phase0_Foundational/G0.1_UMAP_Stability/Results/
"""

import os
import sys
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Fix encoding for Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = "D:/Baashi/PAAD_Physics_Layer"
INPUT_FILE = os.path.join(PROJECT_ROOT, "data/processed/PAAD_fused_matrix.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "GapFixing_PAAD/Phase0_Foundational/G0.1_UMAP_Stability/Results")

# UMAP parameters (matching your PAAD X0)
UMAP_N_NEIGHBORS = 15
UMAP_N_COMPONENTS = 3
UMAP_METRIC = "cosine"
UMAP_MIN_DIST = 0.1
UMAP_SPREAD = 1.0

# PCA parameters (matching your PAAD X0)
N_PCA = 50

# Stability test parameters
N_SEEDS = 20  # 20 seeds for speed
K_CLUSTERS = 6  # Your PAAD has 6 basins
ARI_THRESHOLD = 0.85

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Figures"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Tables"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Embeddings"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Logs"), exist_ok=True)

# Log file
log_file = open(os.path.join(OUTPUT_DIR, "Logs/run_log.txt"), "w", encoding='utf-8')

def log(msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    print(full_msg)
    log_file.write(full_msg + "\n")
    log_file.flush()

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

log("=" * 80)
log("G0.1 — UMAP STABILITY VALIDATION (PAAD)")
log("=" * 80)
log(f"Input file: {INPUT_FILE}")
log(f"Output dir: {OUTPUT_DIR}")
log(f"Number of UMAP runs: {N_SEEDS}")
log(f"Number of clusters (k): {K_CLUSTERS}")
log(f"ARI threshold for stability: {ARI_THRESHOLD}")

# Load fused matrix
log("\n[1] Loading PAAD fused matrix...")

df = pd.read_csv(INPUT_FILE, index_col=0)
log(f"    Loaded {df.shape[0]} samples x {df.shape[1]} features")

sample_ids = df.index.tolist()
X = df.values.astype(np.float32)

# Handle NaN/Inf
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# Standardize features
log(f"    Standardizing features...")
scaler = StandardScaler()
X = scaler.fit_transform(X)

log(f"    Final shape: {X.shape}")

# ============================================================================
# STEP 2: PCA REDUCTION
# ============================================================================

log(f"\n[2] PCA reduction ({N_PCA} components)...")
pca = PCA(n_components=N_PCA)
X_pca = pca.fit_transform(X)
log(f"    PCA shape: {X_pca.shape}")
log(f"    Explained variance: {pca.explained_variance_ratio_.sum():.4f}")

# ============================================================================
# STEP 3: RUN UMAP WITH DIFFERENT SEEDS
# ============================================================================

log(f"\n[3] Running UMAP with {N_SEEDS} different seeds...")

embeddings = []
cluster_labels = []
seeds_used = []

for i, seed in enumerate(range(N_SEEDS)):
    msg = f"    Seed {seed:3d} ({i+1}/{N_SEEDS})..."
    print(msg, end="")
    
    try:
        reducer = umap.UMAP(
            n_neighbors=UMAP_N_NEIGHBORS,
            n_components=UMAP_N_COMPONENTS,
            metric=UMAP_METRIC,
            min_dist=UMAP_MIN_DIST,
            spread=UMAP_SPREAD,
            random_state=seed,
            verbose=False,
            n_jobs=1
        )
        embedding = reducer.fit_transform(X_pca)
        kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=seed, n_init=10)
        labels = kmeans.fit_predict(embedding)
        embeddings.append(embedding)
        cluster_labels.append(labels)
        seeds_used.append(seed)
        print(" OK")
        log(f"    Seed {seed:3d} OK")
    except Exception as e:
        print(f" ERROR: {str(e)[:50]}")
        log(f"    Seed {seed:3d} ERROR: {str(e)[:50]}")
        continue

n_runs = len(embeddings)
log(f"\n    Completed {n_runs}/{N_SEEDS} successful runs")

if n_runs < 2:
    log("ERROR: Need at least 2 successful runs.")
    sys.exit(1)

# ============================================================================
# STEP 4: COMPUTE ARI MATRIX
# ============================================================================

log("\n[4] Computing Adjusted Rand Index (ARI) matrix...")
ari_matrix = np.zeros((n_runs, n_runs))
for i in range(n_runs):
    for j in range(n_runs):
        ari_matrix[i, j] = adjusted_rand_score(cluster_labels[i], cluster_labels[j])

# ============================================================================
# STEP 5: SUMMARY STATISTICS
# ============================================================================

log("\n[5] Computing summary statistics...")
upper_tri_indices = np.triu_indices_from(ari_matrix, k=1)
ari_values = ari_matrix[upper_tri_indices]

mean_ari = np.mean(ari_values)
std_ari = np.std(ari_values)
min_ari = np.min(ari_values)
max_ari = np.max(ari_values)
median_ari = np.median(ari_values)

log(f"\n    ARI Summary (across {len(ari_values)} pairs):")
log(f"    Mean ARI:     {mean_ari:.4f}")
log(f"    Std ARI:      {std_ari:.4f}")
log(f"    Median ARI:   {median_ari:.4f}")
log(f"    Min ARI:      {min_ari:.4f}")
log(f"    Max ARI:      {max_ari:.4f}")

# Stability verdict
if mean_ari >= 0.90:
    verdict = "[PASS] HIGHLY STABLE"
elif mean_ari >= 0.85:
    verdict = "[PASS] STABLE"
elif mean_ari >= 0.75:
    verdict = "[WARN] MODERATELY STABLE -- Proceed with caution"
elif mean_ari >= 0.60:
    verdict = "[WARN] UNSTABLE -- Investigate further"
else:
    verdict = "[FAIL] HIGHLY UNSTABLE -- Landscape is artifact!"

log(f"\n    Stability Verdict: {verdict}")

# ============================================================================
# STEP 6: SAVE RESULTS
# ============================================================================

log("\n[6] Saving results...")

# Save ARI matrix
pd.DataFrame(ari_matrix, index=seeds_used, columns=seeds_used).to_csv(
    os.path.join(OUTPUT_DIR, "Tables/ari_matrix.csv"))

# Save summary
summary_df = pd.DataFrame({
    "Metric": ["mean_ari", "std_ari", "median_ari", "min_ari", "max_ari", "n_runs", "n_seeds_total"],
    "Value": [mean_ari, std_ari, median_ari, min_ari, max_ari, n_runs, N_SEEDS]
})
summary_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/ari_summary.csv"), index=False)

# Save stability report
with open(os.path.join(OUTPUT_DIR, "stability_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("G0.1 -- UMAP STABILITY REPORT (PAAD)\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Samples: {len(sample_ids)}\n")
    f.write(f"Features: {X.shape[1]}\n")
    f.write(f"PCA components: {N_PCA}\n")
    f.write(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}\n")
    f.write(f"UMAP parameters: n_neighbors={UMAP_N_NEIGHBORS}, n_components={UMAP_N_COMPONENTS}, metric={UMAP_METRIC}\n")
    f.write(f"Number of UMAP runs: {N_SEEDS}\n")
    f.write(f"Successful runs: {n_runs}\n")
    f.write(f"Number of clusters (k): {K_CLUSTERS}\n\n")
    f.write("-" * 80 + "\n")
    f.write("ARI SUMMARY\n")
    f.write("-" * 80 + "\n")
    f.write(f"Mean ARI:     {mean_ari:.4f}\n")
    f.write(f"Std ARI:      {std_ari:.4f}\n")
    f.write(f"Median ARI:   {median_ari:.4f}\n")
    f.write(f"Min ARI:      {min_ari:.4f}\n")
    f.write(f"Max ARI:      {max_ari:.4f}\n\n")
    f.write("-" * 80 + "\n")
    f.write(f"VERDICT: {verdict}\n")
    f.write("-" * 80 + "\n\n")
    f.write("INTERPRETATION:\n")
    f.write("  ARI > 0.90  -> Highly stable -- Proceed with confidence\n")
    f.write("  ARI 0.85-0.90 -> Stable -- Proceed\n")
    f.write("  ARI 0.75-0.85 -> Moderately stable -- Report variability\n")
    f.write("  ARI 0.60-0.75 -> Unstable -- Investigate\n")
    f.write("  ARI < 0.60  -> Highly unstable -- FATAL\n")

log(f"    Results saved")

# ============================================================================
# STEP 7: GENERATE FIGURES
# ============================================================================

log("\n[7] Generating figures...")

# Figure 1: ARI Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(ari_matrix, xticklabels=seeds_used, yticklabels=seeds_used,
            cmap='RdYlGn', vmin=0.5, vmax=1.0,
            cbar_kws={'label': 'Adjusted Rand Index (ARI)'}, ax=ax)
ax.set_title(f'PAAD UMAP Stability: ARI Matrix (n={n_runs} runs, k={K_CLUSTERS})\nMean ARI = {mean_ari:.4f} +/- {std_ari:.4f}')
ax.set_xlabel('UMAP Run (Seed)')
ax.set_ylabel('UMAP Run (Seed)')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/ari_heatmap.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    ARI heatmap saved")

# Figure 2: ARI Histogram
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(ari_values, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
ax.axvline(mean_ari, color='red', linestyle='--', linewidth=2, label=f'Mean ARI = {mean_ari:.4f}')
ax.axvline(ARI_THRESHOLD, color='green', linestyle='--', linewidth=2, label=f'Stability Threshold = {ARI_THRESHOLD}')
ax.set_xlabel('Adjusted Rand Index (ARI)')
ax.set_ylabel('Frequency')
ax.set_title(f'ARI Distribution Across {len(ari_values)} Pairwise Comparisons')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/ari_histogram.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    ARI histogram saved")

# Figure 3: Embedding comparison (first vs last run)
if n_runs >= 2:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].scatter(embeddings[0][:, 0], embeddings[0][:, 1], 
                   c=cluster_labels[0], cmap='tab10', s=50, alpha=0.7)
    axes[0].set_title(f'UMAP Run 1 (Seed = {seeds_used[0]})')
    axes[0].set_xlabel('UMAP1')
    axes[0].set_ylabel('UMAP2')
    
    axes[1].scatter(embeddings[-1][:, 0], embeddings[-1][:, 1], 
                   c=cluster_labels[-1], cmap='tab10', s=50, alpha=0.7)
    axes[1].set_title(f'UMAP Run {n_runs} (Seed = {seeds_used[-1]})')
    axes[1].set_xlabel('UMAP1')
    axes[1].set_ylabel('UMAP2')
    
    plt.suptitle(f'PAAD UMAP Embedding Comparison\nARI between runs = {ari_matrix[0, -1]:.4f}')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figures/umap_comparison.png"), dpi=300, bbox_inches='tight')
    plt.close()
    log(f"    UMAP comparison saved")

# ============================================================================
# STEP 8: SAVE EMBEDDINGS
# ============================================================================

log("\n[8] Saving embeddings (selected runs)...")
for i in range(min(5, n_runs)):
    embed_df = pd.DataFrame(embeddings[i], 
                           columns=['UMAP1', 'UMAP2', 'UMAP3'],
                           index=sample_ids[:len(embeddings[i])])
    embed_df['cluster'] = cluster_labels[i]
    embed_df.to_csv(os.path.join(OUTPUT_DIR, f"Embeddings/umap_run_{i+1}_seed_{seeds_used[i]}.csv"))
log(f"    Saved {min(5, n_runs)} embedding files")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

log("\n" + "=" * 80)
log("G0.1 -- UMAP STABILITY COMPLETE (PAAD)")
log("=" * 80)
log(f"\nFINAL VERDICT: {verdict}")
log(f"\nResults saved to: {OUTPUT_DIR}")
log("\nFiles generated:")
log(f"  - Tables/ari_matrix.csv")
log(f"  - Tables/ari_summary.csv")
log(f"  - stability_report.txt")
log(f"  - Figures/ari_heatmap.png")
log(f"  - Figures/ari_histogram.png")
log(f"  - Figures/umap_comparison.png")
log(f"  - Embeddings/umap_run_*.csv")
log("\n" + "=" * 80)

log_file.close()
print(f"\n[OK] G0.1 PAAD COMPLETE! Check the results folder.")

# ============================================================================
# END
# ============================================================================