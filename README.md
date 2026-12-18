# Serology-Free-Dengue-ML-Bangladesh
Serology-Free Early Dengue Risk Stratification Using Routine Hematological Biomarkers

Official analytical repository for the manuscript:
"Serology-Free Early Dengue Risk Stratification Using Routine Hematological Biomarkers: Development, Explainable Machine Learning Interpretation, and Bidirectional Multi-Cohort External Validation in Bangladesh"

Overview

This repository provides the complete, reproducible Python pipeline used for data harmonization, missingness auditing, feature engineering, Youden's J diagnostic threshold estimation, 10-fold stratified cross-validation, SHapley Additive exPlanations (SHAP), clinical Decision Curve Analysis (DCA), calibration evaluation, bidirectional cross-cohort external validation, and socio-environmental subgroup fairness auditing across two independent clinical cohorts in Dhaka, Bangladesh (n = 2,329).

Repository Structure

• dengue_triage_pipeline.py — End-to-end analytical script generating Tables 1–6 and Figures 1–5 (300 DPI).
• requirements.txt — Exact Python package dependencies required to reproduce the environment.
• LICENSE — MIT License for open-source code reuse.
• data/ — Directory for placing the open-access datasets downloaded from Mendeley Data.
• outputs/ — Output directory where high-resolution figures (Fig1–Fig5) are automatically saved.

Data Sources

Both datasets used in this study are publicly available under Creative Commons Attribution 4.0 (CC BY 4.0) licenses:
1. Primary Hospital Derivation Cohort (n = 1,329):
Thakur A, Nasrin S. Comprehensive Dengue Hematology and Clinical Dataset from Bangladesh for Machine Learning and Diagnostic Research, Version 4. Mendeley Data, 2025.
DOI: https://doi.org/10.17632/jsbmtk8hty.4
2. External Community-and-Ward Validation Cohort (n = 1,000):
Ahmad MK, Akter F. A Comprehensive Dengue Dataset of Bangladesh, Version 5. Mendeley Data, 2026.
DOI: https://doi.org/10.17632/zdtc3n6xv2.5

Quickstart & Reproduction Instructions

1. Clone this repository:bash
git clone https://github.com/<your-username>/Serology-Free-Dengue-ML-Bangladesh.git
cd Serology-Free-Dengue-ML-Bangladesh
Use code with caution.
2. Install required dependencies:bash
pip install -r requirements.txt
Use code with caution.
3. Download both datasets from the Mendeley Data DOIs above and place dataset.csv and Dengue Hematology Dataset_bd.csv (or their .zip archives) inside the data/ folder.
4. Execute the full pipeline:bash
python dengue_triage_pipeline.py
Use code with caution.
All statistical tables will be printed to the console, and all 300 DPI publication figures (Fig1_SHAP_Summary.png through Fig5_DCA_and_SHAP_Dependence.png) will be saved in outputs/.

Citation

If you use this code or analytical framework in your research, please cite our manuscript and the underlying Mendeley Data repositories.
