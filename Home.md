# Airline Passenger Class Classifier (PyTorch MLP)

![Airline Passenger Class Classifier (PyTorch MLP): a picture of the project above a band with its logo, its name and dawidolko.pl](https://raw.githubusercontent.com/wiki/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/images/banner.jpg)

A multiclass classification project on the [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) dataset from Kaggle. Despite the dataset's name, the target here is the travel `Class` (**Business**, **Eco**, **Eco Plus**), not satisfaction; the `satisfaction` column is dropped from the features.

The main model is a multilayer perceptron written in PyTorch, tuned with an 18-configuration grid search on a validation split. A scikit-learn Random Forest is the reference model. Both Kaggle CSVs (129,880 rows together) are committed in `data/`, combined, and split 70/15/15 with stratification. Preprocessing is fitted on the training split only, and the test split is used once at the end. A Streamlit dashboard shows the results and can start a full run.

There is no hosted demo. The dashboard runs locally on port 8501.

## Results in the repository

Test set of 19,483 rows, from [`results/airline/model_comparison.csv`](https://github.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/blob/main/results/airline/model_comparison.csv):

| Model | Accuracy | Precision macro | Recall macro | F1 macro |
| --- | --- | --- | --- | --- |
| MLP baseline | 0.7633 | 0.6462 | 0.6666 | 0.6390 |
| MLP tuned | 0.7750 | 0.6497 | 0.6705 | 0.6465 |
| Random Forest | 0.8644 | 0.6791 | 0.6248 | 0.6058 |

The tuned configuration `MLP256x128x64_d0.30_lr1e-03` had the best validation F1 macro (0.6536) in [`results/airline/run_metadata.json`](https://github.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/blob/main/results/airline/run_metadata.json), which also records that the run used the `mps` device. Per-class reports are in `results/airline/classification_report_*.txt`: the Random Forest reaches Eco Plus recall 0.01, the tuned MLP 0.41, which is why the MLP wins on F1 macro while the forest wins on accuracy.

![Side-by-side confusion matrices for the MLP baseline, MLP tuned and Random Forest models](https://raw.githubusercontent.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/main/results/airline/plots/confusion_matrices_side_by_side.png)

## Features

- MLP built from `Linear -> BatchNorm1d -> ReLU -> Dropout` blocks, AdamW, class-weighted `CrossEntropyLoss`, `ReduceLROnPlateau` and early stopping on validation F1 macro
- Grid search: 3 architectures x 3 dropout rates x 2 learning rates, selected on the validation split
- Random Forest reference on the same splits and metrics
- Cleaning of implausible ages, distances, delays and ratings, then median/mode imputation, one-hot encoding and scaling fitted on train only
- Automatic device choice: CUDA, Apple MPS or CPU
- Eight figures in `results/airline/plots/` (EDA, grid search, loss and F1 history, LR schedule, confusion matrices)
- Streamlit dashboard with five tabs (Summary, Reports, Charts, Conclusions, Files) and a sidebar button that runs the experiment

## Tech stack

From [`requirements.txt`](https://github.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/blob/main/requirements.txt): PyTorch (>=2.0,<3), scikit-learn (>=1.3,<2), NumPy, pandas, Matplotlib, seaborn, Streamlit (>=1.28,<2), Jupyter and ipykernel (for the notebook in `docs/`), python-docx. Python 3.10+ per the README; the Docker image uses Python 3.12.

The README contains a long FAQ that explains the method (split sizes, leakage, metrics) in plain terms. The course documentation (Polish) is in [`docs/`](https://github.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/tree/main/docs).

## Pages

- [[Getting Started|Getting-Started]]
- [[Architecture]]
- [[Deployment]]
- [[FAQ]]
- [[Support]]
