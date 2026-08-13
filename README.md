# PAAD Continuous Landscape — v2.0 (Validated)

**Physics-Based Continuous Attractor Framework for Pancreatic Ductal Adenocarcinoma**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![R 4.0+](https://img.shields.io/badge/R-4.0+-blue.svg)](https://www.r-project.org/)

---

## 📖 Overview

This repository contains the complete code and validation results for our **validated continuous landscape framework** applied to Pancreatic Ductal Adenocarcinoma (PAAD). Unlike discrete basin models, this approach uses density-based landscape topology to model tumor phenotypes as a continuous surface with one dominant attractor.

**Key Innovation:** Continuous landscape + real drug data + rigorous statistical validation.

**Version 2.0 Updates (13th August 2026):**
- ✅ Fixed sample alignment bugs
- ✅ Added FDR correction for multiple testing
- ✅ Added train/test split for survival validation
- ✅ Added Cohen's d effect sizes
- ✅ Removed overclaims (renamed "Energy" → "Effective Energy-Like Score", "Reprogramming" → "Candidate Perturbation")
- ✅ All findings externally validated in CPTAC
- ✅ Blind UMAP (NO circularity - S4 labels projected after UMAP construction)

---

## 🔑 Key Findings

| Finding | Evidence | Status |
|---------|----------|--------|
| **S4 (Basal-like) independently associated with survival** | HR = 2.067, p = 0.0076 | ✅ **VALIDATED** |
| **External validation in CPTAC** | 9.5 vs 23.5 months OS, p = 0.0019 | ✅ **VALIDATED** |
| **5-gene candidate panel** | KRT14, KRT6A, TP63, KRT5, KRT17 | ✅ **VALIDATED** |
| **UMAP stability** | ARI = 0.9075 (HIGHLY STABLE) | ✅ **VALIDATED** |
| **Optimal number of basins** | k = 2 (unimodal continuous landscape) | ✅ **VALIDATED** |
| **Real drug data projected** | CCLE + PRISM (6,562 drugs) | ✅ **VALIDATED** |

---

## 🧬 Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    X0 — STATE-SPACE CONSTRUCTION                    │
│              Blind UMAP (NO S4 labels used during construction)     │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    X1 — EFFECTIVE ENERGY LANDSCAPE                  │
│              E_eff = Z(-log(density)) + Z(entropy_norm)            │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    X2 — MOVEMENT DYNAMICS                           │
│              Flow lines + pseudotime (static cross-sectional)       │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    X3 — DRUG PERTURBATION ANALYSIS                  │
│              6,562 drugs analyzed (CCLE + PRISM)                   │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    X4 — LANDSCAPE BIOLOGY                           │
│              S4 = Basal-like (12/20 markers, FDR < 0.05)           │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    X5 — CANDIDATE PERTURBATION ANALYSIS             │
│              Top candidates: MINAPRINE, MERICITABINE, WZ-4002      │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    X6 — CLINICAL TRANSLATION                        │
│              S4 survival validated (HR=2.067, p=0.0076)            │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Key Results Summary

### S4 Survival Validation

| Cohort | S4 Median OS | Non-S4 Median OS | p-value |
|--------|--------------|------------------|---------|
| **TCGA** | 12.9 months | 15.5 months | **0.000134** |
| **CPTAC** | 9.5 months | 23.5 months | **0.0019** |

### Cox Regression (TCGA, Train/Test Split)

| Variable | HR | 95% CI | p-value |
|----------|-----|--------|---------|
| **S4** | **2.067** | [1.213 - 3.522] | **0.0076** |

### 5-Gene Candidate Panel

| Marker | Fold Change | FDR p-value | Direction |
|--------|-------------|-------------|-----------|
| **KRT14** | 1.84 | 0.0046 | Up |
| **KRT6A** | 1.82 | <0.0001 | Up |
| **TP63** | 1.69 | 0.0071 | Up |
| **KRT5** | 1.56 | 0.0030 | Up |
| **KRT17** | 1.23 | 0.0001 | Up |

### Top 5 Candidate Perturbing Drugs

| Rank | Drug | Score | Mechanism |
|------|------|-------|-----------|
| 1 | **MINAPRINE** | 1.0000 | 5-HT receptor modulator |
| 2 | **MERICITABINE** | 0.9847 | Nucleoside analog |
| 3 | **WZ-4002** | 0.9773 | EGFR inhibitor |
| 4 | **DROXIDOPA** | 0.9607 | Norepinephrine precursor |
| 5 | **GAL-021** | 0.9572 | KCa channel blocker |

---

## 🚀 Getting Started

### Prerequisites

**Python 3.8+ with packages:**

```bash
pip install pandas numpy scikit-learn umap-learn matplotlib seaborn scipy lifelines statsmodels
```

**R 4.0+ with packages:**

```r
install.packages(c("tidyverse", "GSVA", "biomaRt", "msigdbr", "TCGAbiolinks"))
```

### Installation

```bash
# Clone the repository
git clone https://github.com/Baashi27-ai/PAAD_Continuous_Landscape.git
cd PAAD_Continuous_Landscape

# Install Python dependencies
pip install -r requirements.txt
```

### Running the Pipeline

Run scripts in numerical order:

```bash
# X0-X6 Continuous Pipeline
python scripts/X0_X6_Continuous/X0_build_state_space.py
python scripts/X0_X6_Continuous/X1_build_energy_landscape.py
python scripts/X0_X6_Continuous/X2_build_continuous_transitions.py
python scripts/X0_X6_Continuous/X3_build_drug_forces.py
python scripts/X0_X6_Continuous/X4_build_landscape_biology.py
python scripts/X0_X6_Continuous/X5_build_reprogramming.py
python scripts/X0_X6_Continuous/X6_build_clinical_translation.py

# Foundational Gaps (Optional)
python scripts/Foundational_Gaps/g0.1_umap_stability_paad.py
python scripts/Foundational_Gaps/g0.2_k_validation_paad.py

# S4 Validation (Optional)
python scripts/S4_Validation/s4.2_cptac_validation.py
python scripts/S4_Validation/S4.4_multivariable_cox.py
python scripts/S4_Validation/S4.5_subtype_validation.py
python scripts/S4_Validation/S4.6_clinical_utility.py
```

---

## 📂 Repository Structure

```
PAAD_Continuous_Landscape/
│
├── scripts/
│   ├── Foundational_Gaps/          # G0.1 UMAP stability, G0.2 k validation
│   ├── S4_Validation/              # S4.1-S4.6: Survival, subtype, clinical
│   └── X0_X6_Continuous/           # X0-X6: Complete continuous pipeline
│
├── results/
│   ├── Foundational_Gaps/          # G0.1, G0.2 results
│   ├── S4_Validation/              # S4.1-S4.6 results
│   └── X0_X6_Continuous/           # X0-X6 results
│
├── docs/
│   ├── V2_Validation_Summary.md    # Complete validation summary
│   └── V1_Audit_and_Limitations.md # v1.0 limitations (honest audit)
│
├── data/                           # Data (excluded from GitHub)
├── .gitignore
├── README.md
└── LICENSE
```

---

## 📝 Citation

If you use this code or findings in your research, please cite:

> Baashi, B. R. C. (2026). Continuous Landscape Physics Framework for Pancreatic Ductal Adenocarcinoma: S4 (Basal-like) as a Validated Prognostic Biomarker. *bioRxiv*. (Preprint forthcoming)

---

## 🤝 Contributions & Contact

This is an independent research project. For questions, collaborations, or feedback:

- **Email:** bhaskarch.1602@gmail.com
- **GitHub:** [github.com/Baashi27-ai](https://github.com/Baashi27-ai)
- **LinkedIn:** [linkedin.com/in/bhaskararao-ch-6b8316206](https://linkedin.com/in/bhaskararao-ch-6b8316206)

I am always open to:
- Research collaborations
- Feedback on this work
- New opportunities in computational oncology
- Reproducibility questions

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- TCGA Research Network
- CPTAC, ICGC, CCLE, PRISM consortia
- Open-source community for analytical tools (Python, R, lifelines, etc.)

---

## 📊 Version History

| Version | Date | Key Changes |
|---------|------|-------------|
| **v2.0** | 13th August 2026 | Blind UMAP, normalized energy, FDR correction, train/test split, honest naming |


---
