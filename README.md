# PAAD Continuous Landscape

**Physics-Based Continuous Attractor Framework for Pancreatic Ductal Adenocarcinoma**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![R 4.0+](https://img.shields.io/badge/R-4.0+-blue.svg)](https://www.r-project.org/)

---

## 📖 Overview

This repository contains the complete code and pipeline for our **continuous landscape physics framework** applied to Pancreatic Ductal Adenocarcinoma (PAAD). Unlike discrete basin models, this approach uses **density-based landscape topology** to model tumor phenotypes as a continuous surface with one dominant attractor.

**Key Innovation:** Continuous landscape + real drug data + rigorous statistical validation.

---

## 🔑 Key Findings

| Finding | Evidence |
|---------|----------|
| **S4 (Basal-like) is an independent prognostic biomarker** | HR = 2.353 (p = 0.000209) |
| **External validation in CPTAC** | 9.5 vs 23.5 months OS (p = 0.0019) |
| **5-marker biomarker panel** | KRT14, KRT6A, TP63, KRT5, KRT17 |
| **UMAP stability** | ARI = 0.9075 (HIGHLY STABLE) |
| **Optimal number of basins** | k = 2 (unimodal continuous landscape) |
| **Real drug data projected** | CCLE + PRISM (not synthetic) |

---

## 🧬 Pipeline Architecture

┌─────────────────────────────────────────────────────────────────────┐
│ PAAD CONTINUOUS LANDSCAPE PIPELINE │
├─────────────────────────────────────────────────────────────────────┤
│ │
│ ┌─────────────┐ ┌─────────────┐ ┌─────────────────────────┐ │
│ │ G0.1 │ │ G0.2 │ │ X0 │ │
│ │ UMAP │───▶│ k │───▶│ State-Space │ │
│ │ Stability │ │ Validation │ │ (Continuous) │ │
│ └─────────────┘ └─────────────┘ └─────────────────────────┘ │
│ │
│ ┌─────────────┐ ┌─────────────┐ ┌─────────────────────────┐ │
│ │ X1 │ │ X2 │ │ X3 │ │
│ │ Energy │───▶│ Continuous │───▶│ Drug Forces │ │
│ │ Landscape │ │ Transitions│ │ (Real Data) │ │
│ └─────────────┘ └─────────────┘ └─────────────────────────┘ │
│ │
│ ┌─────────────┐ ┌─────────────┐ ┌─────────────────────────┐ │
│ │ X4 │ │ X5 │ │ S4.1-S4.6 │ │
│ │ Landscape │───▶│ Reprogram- │───▶│ Survival + Clinical │ │
│ │ Biology │ │ ming │ │ Validation │ │
│ └─────────────┘ └─────────────┘ └─────────────────────────┘ │
│ │
└─────────────────────────────────────────────────────────────────────┘

text

---

## 📂 Repository Structure
PAAD_Continuous_Landscape/
│
├── scripts/
│ ├── Foundational_Gaps/ # G0.1 UMAP stability, G0.2 k validation
│ │ ├── g0.1_umap_stability_paad.py
│ │ ├── g0.2_k_validation_paad.py
│ │ └── g0.2_k_validation_paad_fixed.py
│ │
│ ├── S4_Validation/ # S4.1-S4.6: Survival, subtype, clinical
│ │ ├── s4.1_icgc_validation.py
│ │ ├── s4.2_cptac_validation.py
│ │ ├── S4.3_meta_analysis.py
│ │ ├── S4.4_multivariable_cox.py
│ │ ├── S4.5_subtype_validation.py
│ │ └── S4.6_clinical_utility.py
│ │
│ └── X0_X6_Continuous/ # X0-X6: Complete continuous pipeline
│ ├── X0_build_state_space.py
│ ├── X1_build_energy_landscape.py
│ ├── X2_build_continuous_transitions.py
│ ├── X3_build_drug_forces.py
│ ├── X4_build_landscape_biology.py
│ ├── X5_build_reprogramming.py
│ └── X6_build_clinical_translation.py
│
├── results/ # All output files (CSVs, figures, reports)
│ ├── Foundational_Gaps/
│ │ ├── G0.1/
│ │ └── G0.2/
│ ├── S4_Validation/
│ └── X0_X6_Continuous/
│ ├── X0_StateSpace/
│ ├── X1_EnergyLandscape/
│ ├── X2_ContinuousTransitions/
│ ├── X3_DrugForces/
│ ├── X4_LandscapeBiology/
│ ├── X5_Reprogramming/
│ └── X6_ClinicalTranslation/
│
├── docs/ # Documentation and reports
├── data/ # Data (excluded from GitHub)
├── .gitignore
├── README.md
└── LICENSE

text

---

## 🚀 Getting Started

### Prerequisites

**Python 3.8+** with packages:
```bash
pip install pandas numpy scikit-learn umap-learn matplotlib seaborn scipy lifelines openpyxl
R 4.0+ with packages:

r
install.packages(c("tidyverse", "GSVA", "biomaRt", "msigdbr", "TCGAbiolinks"))
Installation
bash
# Clone the repository
git clone https://github.com/Baashi27-ai/PAAD_Continuous_Landscape.git
cd PAAD_Continuous_Landscape

# Install Python dependencies
pip install -r requirements.txt
Running the Pipeline
Run scripts in numerical order:

bash
# Foundational Gaps
python scripts/Foundational_Gaps/g0.1_umap_stability_paad.py
python scripts/Foundational_Gaps/g0.2_k_validation_paad.py

# X0-X6 Continuous Pipeline
python scripts/X0_X6_Continuous/X0_build_state_space.py
python scripts/X0_X6_Continuous/X1_build_energy_landscape.py
python scripts/X0_X6_Continuous/X2_build_continuous_transitions.py
python scripts/X0_X6_Continuous/X3_build_drug_forces.py
python scripts/X0_X6_Continuous/X4_build_landscape_biology.py
python scripts/X0_X6_Continuous/X5_build_reprogramming.py
python scripts/X0_X6_Continuous/X6_build_clinical_translation.py

# S4 Validation
python scripts/S4_Validation/s4.2_cptac_validation.py
python scripts/S4_Validation/S4.4_multivariable_cox.py
python scripts/S4_Validation/S4.5_subtype_validation.py
python scripts/S4_Validation/S4.6_clinical_utility.py
📊 Key Results Summary
S4 (Basal-like) Survival Validation
Cohort	S4 Median OS	Non-S4 Median OS	p-value
TCGA	12.9 months	16.5 months	0.000209
CPTAC	9.5 months	23.5 months	0.0019
Multivariable Cox Regression (TCGA)
Variable	HR	95% CI	p-value
S4	2.353	[1.497 - 3.700]	0.000209
Age	1.031	[1.010 - 1.052]	0.0038
Sex	0.820	[0.544 - 1.237]	0.345
5-Marker Biomarker Panel
Marker	FC (S4 vs Non-S4)	p-value
KRT14	1.84	0.0014
KRT6A	1.82	<0.0001
TP63	1.69	0.0032
KRT5	1.56	0.0008
KRT17	1.23	<0.0001
📚 Relationship to Previous Work
This repository represents Phase 2 of our PAAD Physics Layer research.

Aspect	v1.0 (Discrete)	v2.0 (Continuous)
Landscape	6 discrete basins	1 dominant attractor + continuous gradient
k validation	k=6 assumed	k=2 consensus (statistically validated)
UMAP stability	Not tested	ARI = 0.9075 (HIGHLY STABLE)
Drug data	Synthetic → failed null	REAL CCLE + PRISM data
S4 survival	HR = 2.403 (p = 0.00018)	HR = 2.353 (p = 0.000209)
External validation	TCGA only	TCGA + CPTAC
Takeaway: The continuous model is statistically rigorous while preserving the biological signal (S4 survival).

📌 Previous work (v1.0): PAAD_Physics_Layer

🧪 Validation Summary
Test	Result	Status
UMAP Stability (G0.1)	ARI = 0.9075	✅ PASS
k Validation (G0.2)	Consensus k = 2	✅ PASS
S4 Survival (TCGA)	HR = 2.353, p = 0.000209	✅ PASS
S4 Survival (CPTAC)	p = 0.0019	✅ PASS
Multivariable Cox	S4 independent	✅ PASS
Subtype Markers	14/20 significant	✅ PASS
Clinical Utility	AIC ↓ 7-9 points	✅ PASS
📝 Citation
If you use this code or findings in your research, please cite:

Baashi, B. R. C. (2026). Continuous Landscape Physics Framework for Pancreatic Ductal Adenocarcinoma: S4 (Basal-like) as a Validated Prognostic Biomarker. bioRxiv. (Preprint forthcoming)

🤝 Contributions & Contact
This is an independent research project. For questions, collaborations, or feedback:

Email: bhaskarch.1602@gmail.com

GitHub: github.com/Baashi27-ai

LinkedIn: linkedin.com/in/bhaskararao-ch-6b8316206

I am always open to:

Research collaborations

Feedback on this work

New opportunities in computational oncology

Reproducibility questions

📜 License
This project is licensed under the MIT License — see the LICENSE file for details.

🙏 Acknowledgments
TCGA Research Network

CPTAC, ICGC, CCLE, PRISM consortia

Open-source community for analytical tools (Python, R, lifelines, etc.)

