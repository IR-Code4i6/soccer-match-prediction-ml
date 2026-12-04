# Soccer Match Prediction ML

**Group 14 | Machine Learning | Final Project (Milestone 6)**

## 1. Project Summary

This project investigates whether historical team performance can predict English Premier League match outcomes before kickoff. The task is a three-class classification problem:

- **H:** Home win
- **D:** Draw
- **A:** Away win

We compare a majority-class benchmark, Logistic Regression, Random Forest, and multilayer perceptrons (MLPs), including variants using Principal Component Analysis (PCA). We investigate feature selection, historical window length, hyperparameter tuning, overfitting, and robustness.

Our validation-selected final model is a Random Forest with 200 trees and a maximum depth of 2, using Feature Group C and a 10-match history window. It achieved a mean test accuracy of **46.7%** and macro F1 of **0.426 ± 0.029** across five random seeds. The majority-class benchmark achieved 44.4% accuracy and 0.205 macro F1.

## 2. Environment Setup

The documented project environment is CPython 3.11.0 on Windows x86-64. Install the pinned dependencies in `requirements.txt`, including NumPy, pandas, scikit-learn, SciPy, Matplotlib, Seaborn, nbconvert, and ipykernel.

Clone the repository and run the following commands in PowerShell from the repository root:

```powershell
git clone https://github.com/IR-Code4i6/soccer-match-prediction-ml.git
cd soccer-match-prediction-ml
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The commands below use the virtual environment's Python directly, so activation is optional. Ensure SciPy is pinned to the version used for the final evaluation.

### Reference hardware

- Processor: AMD Ryzen 7 PRO 7840HS (3.80 GHz)
- RAM: 32 GB
- Graphics: NVIDIA RTX A500 Laptop GPU (4 GB), AMD Radeon 780M
- Operating system: Windows, 64-bit

These are the main computer's specifications; the models use scikit-learn and do not require GPU acceleration.

## 3. Data Setup

### Dataset

Source: [Football-Data.co.uk](https://football-data.co.uk/data.php), English Premier League 2025–26 season (`E0.csv`). The raw dataset contains 380 matches and 132 columns. The cleaning notebook produces a dataset with 380 matches and 24 columns.

The data are third-party football statistics. Consult the provider's terms before redistributing them; the project does not claim ownership of the source dataset or grant a separate data license.

Ensure the original dataset is located at `Data/E0.csv`. If `Data/E0_cleaned.csv` is already available and matches the original project dataset, the cleaning step can be skipped for main result regeneration.

### Reproduce data cleaning

Register a Jupyter kernel for the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name soccer-match-prediction-ml --display-name "Soccer Match Prediction ML"
```

Execute the cleaning notebook:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --stdout --ExecutePreprocessor.timeout=120 --ExecutePreprocessor.kernel_name=soccer-match-prediction-ml Filtering_Cleaning.ipynb > $null
```

This reads `Data/E0.csv` and generates `Data/E0_cleaned.csv`. The executed notebook's JSON output is discarded; the source notebook is unchanged. Alternatively, open the notebook in a Jupyter-compatible editor and run all cells using the registered kernel.

### Feature engineering and preprocessing

Features are calculated using the previous 3, 5, or 10 venue-specific matches. Home-team features use previous home matches, and away-team features use previous away matches.

| Feature group | Historical statistics | Features per window |
| --- | --- | ---: |
| A | Goals scored and conceded | 4 |
| B | Group A + points earned | 6 |
| C | Group B + shots on target | 8 |

A separate recency experiment compares the latest five venue-specific appearances against the preceding five. Historical features are calculated before adding the current match to team history, avoiding direct use of its outcome. This is a sequential prediction setup: earlier completed fixtures can inform later predictions.

The pipeline uses median imputation with missing-value indicators, standard scaling for Logistic Regression and MLP, and optional PCA for MLP. Preprocessing transformers are fitted on the fitting data only.

### Chronological split

Each eligible match requires at least 10 previous home appearances for the home team and 10 previous away appearances for the away team. Of the 380 matches, 200 are used as warm-up history and 180 are eligible for modeling.

| Split | Matches | Date range |
| --- | ---: | --- |
| Training | 125 | 2026-01-06 to 2026-04-19 |
| Validation | 28 | 2026-04-19 to 2026-05-09 |
| Test | 27 | 2026-05-09 to 2026-05-24 |

The approximate 70/15/15 split is chronological and row-based, so dates may appear in neighboring splits. The original split is retained for reproducibility.

## 4. Main Result Regeneration

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe reproduce.py
```

If the virtual environment is activated, the equivalent command is:

```bash
python reproduce.py
```

**Recorded elapsed time: 9.43 seconds** on the project environment. Runtime may vary with hardware, software versions, and system load.

The script loads the cleaned dataset, checks the original split sizes, refits the eight final model configurations on the combined training and validation sets (153 matches), and evaluates them on the same 27 test matches. It uses Group C, window 10, and seed entries `42, 0, 1, 2, 3`, producing 40 evaluation records. The majority and Logistic Regression baselines retain their fixed configurations across seed entries.

The primary metric is macro F1, which gives equal weight to all three outcome classes. Accuracy is also reported. The script calculates means, sample standard deviations, and 95% t-confidence intervals across seed entries.

### Generated outputs

Each run writes to a new UTC-timestamped directory under `results/reproduced/`, preserving earlier results:

```text
results/reproduced/<run_timestamp>/
├── final_evaluation.csv
├── final_evaluation_per_seed.csv
├── main_results.png
└── regeneration_manifest.json
```

| File | Description |
| --- | --- |
| `final_evaluation.csv` | Primary comparison table with mean scores, standard deviations, confidence intervals, and mean training times |
| `final_evaluation_per_seed.csv` | Individual seed results, training times, and confusion matrices |
| `main_results.png` | Main model comparison figure with macro F1 confidence intervals |
| `regeneration_manifest.json` | Execution status, elapsed time, software environment, seeds, split counts, and dataset/source SHA-256 hashes |

### Full diagnostic regeneration

To also reproduce tuning, error analysis, sensitivity, robustness, and feature ablation:

```powershell
.\.venv\Scripts\python.exe reproduce.py --all
```

This runs the additional diagnostics before final evaluation and stores their outputs in the timestamped results directory. It retains the previously selected final configurations rather than selecting new ones from test results. The full run takes longer than the main-only command; its elapsed time has not been recorded here.

## 5. Expected Output and Main Results

The regenerated metrics should approximately match the following Milestone 5 results. Training times and minor numerical differences may vary across environments.

| Model | Test accuracy | Test macro F1 (mean ± SD) | 95% F1 CI |
| --- | ---: | ---: | --- |
| Majority-class benchmark | 44.4% | 0.205 ± 0.000 | [0.205, 0.205] |
| Logistic Regression | 40.7% | 0.389 ± 0.000 | [0.389, 0.389] |
| Random Forest (default) | 36.3% | 0.341 ± 0.034 | [0.299, 0.384] |
| **Random Forest (depth 2)** | **46.7%** | **0.426 ± 0.029** | **[0.390, 0.463]** |
| MLP (32), alpha 0.001 | 34.1% | 0.321 ± 0.080 | [0.222, 0.421] |
| MLP (32), alpha 10 | 45.2% | 0.396 ± 0.033 | [0.355, 0.438] |
| MLP (32) + PCA (95%) | 33.3% | 0.318 ± 0.064 | [0.239, 0.397] |
| MLP (32) + PCA (90%) | 37.8% | 0.338 ± 0.058 | [0.265, 0.411] |

The tuned Random Forest improved mean test macro F1 by 0.085 over the untuned forest. Its interval overlaps with that of the tuned MLP; overlap alone is not a significance test. These intervals describe seed variation on the same matches, not uncertainty across new match samples.

### Tuning and error analysis

Hyperparameter tuning evaluated 19 settings across five seeds (95 runs) using validation macro F1. The selected Random Forest depth of 2 achieved a mean validation macro F1 of 0.581. Other sweeps investigated minimum leaf size, MLP regularization, and PCA retained variance.

In the seed-42 error analysis, both tuned and untuned Random Forests correctly classified 18 of 28 validation matches (64.3%). Tuning reduced the training–validation F1 gap, but validation F1 was slightly lower (0.621 versus 0.636). Validation permutation importance identified home points, away shots on target, and home goals conceded as the highest-ranked features by mean importance.

Sensitivity and robustness experiments investigated history length, reduced training data, missing features, and feature ablation. These are diagnostic comparisons, not additional test-based model selection.

## 6. Earlier Milestone Experiments

The original Milestone 3 workflow remains available:

```powershell
.\.venv\Scripts\python.exe main.py --task pipeline
.\.venv\Scripts\python.exe main.py --task baseline
.\.venv\Scripts\python.exe main.py --task experiments
```

The baseline uses Group C, window 5. The experiments command compares 70 model-feature combinations on validation macro F1, refits the selected configuration on train + validation, and evaluates it on test. These earlier results are distinct from the final five-seed comparison.

| Model (original baseline) | Test accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority-class benchmark | 0.444444 | 0.148148 | 0.333333 | 0.205128 |
| Logistic Regression | 0.370370 | 0.425000 | 0.333333 | 0.342287 |

The original selected Random Forest (Group C, window 10, untuned) achieved test accuracy of 0.333333 and macro F1 of 0.318835 in its single-seed evaluation.

### Individual experiment commands

```powershell
.\.venv\Scripts\python.exe -m src.tuning
.\.venv\Scripts\python.exe -m src.error_analysis
.\.venv\Scripts\python.exe -m src.section46_experiments
.\.venv\Scripts\python.exe -m src.final_evaluation
```

Unlike `reproduce.py`, standalone experiment commands may overwrite their associated files in `results/`.

| Command | Main output |
| --- | --- |
| `main.py --task pipeline` | Console split counts and training class distribution |
| `main.py --task baseline` | `baseline_results.csv`, `baseline_classification_report.csv`, `baseline_data_summary.csv` |
| `main.py --task experiments` | `validation_results.csv`, `final_test_results.csv` |
| `-m src.tuning` | `tuning_results.csv`, `tuning_results_per_seed.csv` |
| `-m src.error_analysis` | Confusion matrices, class metrics, prediction errors, permutation importance, and overfitting comparison |
| `-m src.section46_experiments` | Sensitivity, robustness, and ablation tables and figures |
| `-m src.final_evaluation` | `final_evaluation.csv`, `final_evaluation_per_seed.csv` |

Confusion matrices use actual outcomes as rows and predicted outcomes as columns, ordered H, D, A.

## 7. Repository Structure

```text
soccer-match-prediction-ml/
├── Data/
│   ├── E0.csv
│   └── E0_cleaned.csv
├── src/
│   ├── baseline.py
│   ├── data_pipeline.py
│   ├── experiments.py
│   ├── neural_network.py
│   ├── random_forest.py
│   ├── tuning.py
│   ├── error_analysis.py
│   ├── section46_experiments.py
│   └── final_evaluation.py
├── results/
│   └── reproduced/          # Created by reproduce.py
├── Filtering_Cleaning.ipynb
├── main.py
├── reproduce.py
├── requirements.txt
└── README.md
```

The results package includes experimental CSVs, figures, and a reconstructed summary experiment log. The log documents selected comparisons retrospectively; missing historical metadata should not be interpreted as recorded measurements.

## 8. Limitations and Future Work

- The project uses one league and season, with only 28 validation and 27 test matches after feature preparation.
- Five seeds provide limited uncertainty estimates and do not measure variation across different match samples.
- The row-based chronological split can place fixtures from the same date in neighboring splits. A future evaluation should group fixtures by date or kickoff time.
- The test set was examined during earlier milestones, limiting its independence as a final unseen evaluation.
- Historical team statistics do not capture all relevant factors, such as injuries, lineups, or tactical changes.
- Tuning budgets differ across model families, and the tuning stage focuses on Group C, window 10.
- MLP training may reach the iteration limit before convergence.

Future work should expand the dataset across multiple seasons and leagues, use rolling chronological validation, investigate additional pre-match features, and evaluate the final configuration on a genuinely untouched future test period.

## 9. Team Members

- Irfan Nasery
- Mohammad Ihsan Wadid
- Levent Cakir
- Bruce Hatten

## 10. Presentations and Demo

### Milestone 3 Demo

[![Watch the Milestone 3 demo](https://img.youtube.com/vi/PSxzFBh0fqg/0.jpg)](https://www.youtube.com/watch?v=PSxzFBh0fqg)

### Milestone 4 Presentation

[Watch the Milestone 4 presentation](https://github.com/user-attachments/assets/3bcebbc7-6d10-4d07-a2b7-b6088af921ca)

### Final Demo

https://streamable.com/gsbywc (High Quality Version)

https://github.com/user-attachments/assets/f7f92115-8e7e-41dc-9af5-3426d14f53bc (Low Quality Version)






## 11. References

- [Football-Data.co.uk — Historical football results and statistics](https://football-data.co.uk/data.php)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [SciPy documentation](https://docs.scipy.org/doc/scipy/)
