# Architecture

## Files

```text
Airline-Passenger-Classifier-Python-MLP-Classifier-Python/
├── airline_project/
│   ├── config.py          paths, columns, split ratios, seed 42, baseline config, grid values
│   ├── preprocessing.py   seeding, cleaning, stratified split, fit/transform of the preprocessor
│   ├── model.py           AirlineMLP and device selection
│   └── experiment.py      training loop, grid search, evaluation, plots, conclusions
├── run_experiment.py      CLI entry point
├── streamlit_app.py       dashboard
├── data/train.csv, test.csv
├── results/airline/       committed results and plots
├── docs/                  pipeline diagram, notebook, course documentation (DOCX)
└── .tools/docker/
```

## Data preparation (`preprocessing.py`)

1. Both CSVs are concatenated (129,880 rows).
2. `Unnamed: 0`, `id` and `satisfaction` are dropped (`DROP_COLUMNS` in `config.py`).
3. `remove_unrealistic_values` sets to NaN: age below 0 or above 100, flight distance of 0 or less, delays below 0 or above 1440 minutes, service ratings outside 0 to 5.
4. `podziel_dane_stratyfikowane` splits 70/15/15 stratified by `Class` (90,915 / 19,482 / 19,483).
5. `fit_preprocessor(train_df)` fits median imputation and `StandardScaler` for the 18 numeric columns and mode imputation plus `OneHotEncoder(handle_unknown="ignore")` for the 3 categorical ones. `transformuj_cechy` applies them to all splits, giving 24 input features.

![Distribution of the Class target showing Business and Eco near-parity and Eco Plus as a small minority class](https://raw.githubusercontent.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/main/results/airline/plots/class_distribution.png)

## Model (`model.py`)

`AirlineMLP` stacks hidden blocks of `Linear -> BatchNorm1d -> ReLU -> Dropout` and ends with a 3-unit output layer. `wybierz_urzadzenie` picks CUDA, then MPS, then CPU.

## Experiment (`experiment.py`)

- `zbuduj_siatke`: hidden sizes (128,64), (256,128,64), (512,256,128); dropout 0.1, 0.2, 0.3; learning rate 1e-3, 5e-4
- `trenuj_mlp`: AdamW (`weight_decay=1e-4`), class-weighted cross-entropy, batch size 1024, `ReduceLROnPlateau`, early stopping on validation F1 macro
- Baseline: `baseline_MLP128_64` (dropout 0.2, lr 1e-3, up to 35 epochs, patience 6). Tuned: the best grid configuration (up to 30 epochs, patience 5)
- Random Forest: `RandomForestClassifier(random_state=42, n_jobs=-1)` with default hyperparameters
- All three are evaluated once on the test split; metrics, reports, plots and metadata are written to `results/airline/`

![Validation F1-macro across the 18 grid-search configurations](https://raw.githubusercontent.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/main/results/airline/plots/grid_search_comparison.png)

## Data flow

```mermaid
flowchart LR
    A[data/train.csv + data/test.csv] --> B[drop columns, clean outliers]
    B --> C[stratified split 70/15/15]
    C -->|train only| D[fit imputers, scaler, one-hot]
    D --> E[transform train / val / test]
    E --> G[grid search: 18 MLPs, scored on val]
    G --> T[tuned MLP]
    E --> BL[baseline MLP]
    E --> RF[Random Forest]
    T & BL & RF -->|test, once| R[results/airline: CSV, TXT, JSON, plots]
    R --> S[streamlit_app.py]
```

![Pipeline diagram: combining the Kaggle train and test CSVs, a stratified 70/15/15 split, preprocessing fitted on train only, an 18-configuration MLP grid search validated on the validation split, training of the baseline and tuned models plus a Random Forest reference, and a single final evaluation on the test split](https://raw.githubusercontent.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/main/docs/diagrams/pipeline.svg)
