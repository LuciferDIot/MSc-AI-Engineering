# RGU MSc Artificial Intelligence Engineering: Semester 1 Archive

This repository collects lecture materials, tutorial notebooks, coursework implementations, study/viva guides, and final reports for three Semester 1 modules at **Robert Gordon University Aberdeen** (2026-2027).

> **Note on Large Datasets & Model Weights:** Raw Kaggle retinal fundus images (~91 GB), preprocessed 384x384 image caches, large feature tables (`> 5 MB`), virtual environments (`.venv/`), and trained binary model weights (`*.pt`, `*.joblib`) are excluded via `.gitignore` so the repository stays lightweight and easy to clone. Each external dataset directory contains its own `DATASET.txt` with source URLs, citations, and setup details. Small summary CSVs, publication plots, lecture slides/PDFs, code notebooks, R scripts, and reports are all included.

---

## Repository Structure

```text
RGU/
├── .gitignore
├── README.md
├── Data Analysis/                    # CMM703: Data Analysis (R & R Markdown)
│   ├── w_01/ ... w_10/               # Weekly lectures, labs & datasets
│   └── CW/
│       ├── CMM703 Assessment Brief - Coursework.pdf
│       ├── dataset_generator.Rmd     # Seeded 10,000-student data generator
│       ├── Submission/
│       │   ├── 2625227.Rmd           # Executable coursework source (Tasks 1-3)
│       │   ├── DATASET.txt           # World Bank WDI data source citation
│       │   ├── public_health_wdi_2014_2024.csv
│       │   └── student_performance_2625227.csv
│       └── Study_and_Viva_Notes/     # Viva & study revision materials
│
├── Data Mining/                      # CMM704: Data Mining (Python, PyTorch, scikit-learn)
│   ├── w_01/, w_02_03/, w_04/ ... w_10/
│   ├── Augmenting Interpretable Models with LLMs.pdf
│   └── CW/
│       ├── CMM704-CW.pdf
│       ├── CMM704_Comprehensive_Report_2625227.docx
│       ├── ML_Models_and_Metrics_CheatSheet.md
│       ├── Q1_Viva_Study_Note.md
│       ├── Q1/
│       │   ├── Q1_Classification.ipynb
│       │   ├── diabetic-retinopathy-detection/trainLabels.csv
│       │   └── q1_outputs/           # Summary CSVs & figures (image caches/weights gitignored)
│       └── Q2/
│           ├── Q2_Clustering.ipynb
│           ├── air+quality/          # UCI Air Quality CSV & XLSX
│           └── q2_outputs/           # Drift/clustering CSVs & 14 figures
│
└── Principles of AI/                 # CEM729: Principles of Artificial Intelligence
    ├── w_01/ ... w_11/               # Weekly lectures & tutorials
    └── CW/
        ├── Assessment Brief - Principles of AI.pdf
        ├── CEM729_Coursework_2625227.docx
        ├── task1/                    # Informed/Uninformed Search (BFS vs. UCS)
        ├── task2/                    # Variable-Terrain Search (A*, IDDFS) & Alpha-Beta Pruning
        ├── task3/                    # First-Order Logic & Prolog (`university_kb.pl` + verifier)
        ├── task4/                    # Multi-Paradigm AMT Control (MLP, Q-Learning, Rules, NLP/LLM)
        └── task5/                    # Victim Perception & MC Dropout Uncertainty
```

---

## Reproducing Coursework Environments

### 1. CMM703: Data Analysis (R)
Install required R packages and knit `Data Analysis/CW/Submission/2625227.Rmd`:
```r
install.packages(c("tidyverse", "car", "lmtest", "pROC", "ResourceSelection", "MASS", "rmarkdown", "knitr"))
rmarkdown::render("Data Analysis/CW/Submission/2625227.Rmd")
```
To regenerate a student dataset for another index number, edit `RGU_INDEX` in `Data Analysis/CW/dataset_generator.Rmd` and run it.

### 2. CMM704: Data Mining & CEM729: Principles of AI (Python)
Create a virtual environment and install core packages:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install numpy pandas scipy scikit-learn matplotlib seaborn jupyter nbclient tqdm joblib opencv-python pillow timm torch torchvision
```
- **CMM704 Q1 (Diabetic Retinopathy):** Download the Kaggle [Diabetic Retinopathy Detection](https://www.kaggle.com/competitions/diabetic-retinopathy-detection) images into `Data Mining/CW/Q1/diabetic-retinopathy-detection/train/` before running training cells in `Q1_Classification.ipynb`. If trained weights are present under `q1_outputs/models/`, **Section `6.0`-`6.4`** runs evaluation independently without re-training.
- **CMM704 Q2 (Urban Air Quality):** All input files (`AirQualityUCI.csv` / `.xlsx`) and `Q2_Clustering.ipynb` run out-of-the-box.
- **CEM729 (Tasks 1-5):** All five notebooks (`task1_search.ipynb` through `task5_victim_uncertainty.ipynb`) and `task3/university_kb.pl` run directly with zero external dataset downloads.
