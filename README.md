# Microglia AD Prediction

**Donor-level Alzheimer's disease classification using microglial transcriptomic profiles and machine learning.**

## Overview

This project investigates whether gene-expression profiles of human microglia can distinguish Alzheimer's disease (AD) donors from control donors using machine learning.

The project integrates transcriptomic data processing, differential gene expression analysis, feature engineering, model development, model interpretation, and robustness assessment.

Two classification models were developed and evaluated:

- **Random Forest** — primary model.
- **Elastic Net Logistic Regression** — secondary comparison model.

A Streamlit web application was developed to allow users to upload donor-level gene-expression data and generate predictions.

> **Research disclaimer:** This project is an exploratory research prototype. Its predictions are not clinical diagnoses and must not be interpreted as individual clinical risk estimates.

---

## Research Objectives

1. Investigate AD-associated transcriptional changes in human microglia.
2. Identify genes and biological pathways associated with AD.
3. Develop machine learning models to distinguish AD from control donors.
4. Interpret model predictions using SHAP and biological literature.
5. Evaluate model stability and cross-dataset generalization.
6. Develop an interactive application for donor-level prediction.

---

## Dataset and Cohort

Data were obtained from the CELLxGENE Census.

The final cohort consisted of two matched studies using dorsolateral prefrontal cortex (DLPFC) brain tissue and 10x Genomics 3' v3 single-nucleus sequencing data.

| Characteristic | AD | Control |
|---|---:|---:|
| Donors | 353 | 272 |
| Microglial cells | 73,649 | 52,241 |
| Total |  | **125,890 cells** |

**Final analysis cohort:**
- 625 donors.
- 125,890 microglial cells.
- 61,497 initial gene features.
- 27 donors excluded because they had fewer than 20 cells.

The analysis was conducted at the donor level to reduce cell-level pseudoreplication.

---

## Computational Workflow

### 1. Cohort Feasibility and Data Acquisition

- Evaluated study metadata and cohort availability.
- Identified comparable AD and control datasets.
- Retrieved microglial expression profiles and associated metadata from CELLxGENE Census.

### 2. Preprocessing and Quality Control

- Evaluated total counts, detected genes, mitochondrial percentage, and ribosomal percentage.
- Applied cell-level quality-control assessment.
- Aggregated cell-level expression counts into donor-level pseudobulk profiles.
- Removed donors with fewer than 20 cells.

### 3. Pseudobulk Normalization

- Generated raw donor-level pseudobulk count matrices.
- Applied edgeR TMM normalization.
- Converted normalized counts into log2 counts per million (log2-CPM).
- Benchmarked the Python normalization implementation against edgeR.

### 4. Exploratory Data Analysis

- Principal Component Analysis (PCA).
- Uniform Manifold Approximation and Projection (UMAP).
- Differential gene expression analysis using edgeR.
- Gene co-expression and correlation analysis.

**Key findings:**
- PCA and UMAP showed substantial overlap between AD and control donors.
- Differential expression analysis identified 2,969 genes with FDR < 0.05.
- 1,423 genes were higher in AD, while 1,546 were lower in AD.
- Only 48 significant genes had an absolute log2 fold change of at least 1.

### 5. Feature Engineering

Three feature strategies were investigated:

| Feature strategy | Dimensions |
|---|---:|
| Gene-based | 12,655 |
| Selected genes | 2,969 |
| Pathway-based | 1,428 |

Pathway features were generated using Reactome gene sets and single-sample gene set enrichment analysis (ssGSEA).

### 6. Model Development

Five classification algorithms were evaluated:

- Logistic Regression
- Elastic Net Logistic Regression
- Linear Support Vector Machine
- RBF Support Vector Machine
- Random Forest

The dataset was divided into:
- Development cohort: 500 donors.
- Independent test cohort: 125 donors.

Nested cross-validation was used for model selection and hyperparameter tuning.

Gene selection was performed within the training folds to reduce information leakage.

### 7. Model Evaluation

Random Forest and Elastic Net were selected for final evaluation.

**Independent test-set performance:**

| Metric | Random Forest | Elastic Net |
|---|---:|---:|
| Accuracy | 0.744 | 0.736 |
| Sensitivity | 0.845 | 0.803 |
| Specificity | 0.611 | 0.648 |
| F1-score | 0.789 | 0.776 |
| ROC-AUC | 0.773 | 0.800 |
| PR-AUC | 0.790 | 0.817 |

Paired bootstrap analysis with 5,000 iterations did not establish a statistically clear performance advantage for either model.

Random Forest was selected as the primary application model because of its numerically higher sensitivity, accuracy, and F1-score on the independent test set. Elastic Net was retained as a secondary comparison.

### 8. Model Interpretation

SHAP was used to investigate influential genes contributing to model predictions.

Genes of interest included:

| Gene | AD-associated expression | Interpretation |
|---|---|---|
| PTPRG | Higher | Membrane-associated phosphatase involved in cellular signaling |
| TNFRSF11B | Higher | Encodes osteoprotegerin, potentially involved in immunoregulatory responses |
| ENSG00000259678 | Higher | Annotated as the long noncoding RNA RP11-707P17.1 |
| MRC1 | Lower | Encodes the mannose receptor CD206, involved in immune regulation and endocytic activity |

Additional findings highlighted potential involvement of:
- Immune and inflammatory signaling.
- Purinergic receptor signaling.
- Phagocytosis and cytoskeletal regulation.
- Cellular metabolism and membrane remodeling.

These findings represent potential biological associations, not demonstrated causal mechanisms.

### 9. Robustness Assessment

Cross-dataset generalization was evaluated using Leave-One-Dataset-Out (LODO) validation.

| Metric | Random Forest | Elastic Net |
|---|---:|---:|
| Mean LODO ROC-AUC | 0.643 | 0.599 |
| Minimum directional LODO ROC-AUC | 0.586 | 0.543 |
| Mean development CV ROC-AUC | 0.807 | 0.815 |
| Mean fold gene Jaccard | 0.655 | 0.655 |
| Genes selected in all folds | 61 | 61 |

Although both models showed reasonably consistent gene selection, their cross-dataset transfer performance was limited.

This highlights an important limitation: good internal validation performance does not necessarily translate into reliable generalization across independent datasets.

---

## Streamlit Web Application

The application provides an interface for donor-level AD prediction using the trained models.

### Features

- CSV expression-data upload.
- Input structure and feature validation.
- Automatic gene-feature alignment.
- Random Forest and Elastic Net predictions.
- Donor-level AD class probabilities.
- Cohort-level prediction summaries.
- Model agreement comparison.
- Downloadable prediction results.

### Input Requirements

The application expects:

| Requirement | Description |
|---|---|
| Input format | CSV |
| Prediction unit | One donor per row |
| Identifier | `donor_id` |
| Gene features | 61,497 Ensembl gene IDs |
| Normalization | edgeR TMM-normalized log2-CPM |
| Optional metadata | `dataset_id`, `sex` |

The application does not currently perform raw-count normalization or single-cell-to-pseudobulk aggregation.

### Run Locally

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd microglia_AD
```

Activate the project's virtual environment:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
streamlit run app/app.py
```

The application will provide a local URL in the terminal.

---

## Repository Structure

```text
microglia_AD/
│
├── app/
│   ├── app.py
│   ├── model_utils.py
│   ├── preprocessing.py
│   ├── validation.py
│   │
│   ├── metadata/
│   │   ├── feature_manifest.csv
│   │   └── model_config.json
│   │
│   └── models/
│       ├── random_forest.joblib
│       └── elastic_net.joblib
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── features/
│
├── notebooks/
│   ├── 01_cohort_feasibility.ipynb
│   ├── 02_data_acquisition.ipynb
│   ├── 03_pre-processing_cell-qc.ipynb
│   ├── 04_pre-processing_bulk-norm.ipynb
│   ├── 05_exploratory_data_analysis.ipynb
│   ├── 06_feature_engineering.ipynb
│   ├── 07_model_development.ipynb
│   ├── 08_model_evaluation.ipynb
│   ├── 09_model_interpretation.ipynb
│   └── 10_model_robustness.ipynb
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── models/
│
├── microglia_AD_test_input.csv
├── requirements.txt
├── README.md
└── .gitignore
```

*The repository structure above is a simplified overview. Some intermediate data and result directories may contain additional files.*

---

## Limitations

Several limitations should be considered when interpreting the results:

1. **Cross-dataset generalization:** LODO performance indicates limited transferability between datasets.
2. **Cohort representation:** The analysis is restricted to the selected DLPFC microglial datasets.
3. **Biological interpretation:** SHAP importance and differential expression identify associations, not causation.
4. **Prediction uncertainty:** Model-estimated probabilities are not clinical risk estimates.
5. **External validation:** Independent external validation is still required before considering clinical or translational applications.

---

## Technologies

- Python
- R
- CELLxGENE Census
- Scanpy
- AnnData
- NumPy
- Pandas
- SciPy
- edgeR
- scikit-learn
- SHAP
- Reactome
- Streamlit
- Joblib

---

## Acknowledgements

This project uses transcriptomic data made available through CELLxGENE Census and associated contributing studies.

The work integrates computational biology, transcriptomics, machine learning, and bioinformatics to investigate disease-associated microglial expression patterns in Alzheimer's disease.
