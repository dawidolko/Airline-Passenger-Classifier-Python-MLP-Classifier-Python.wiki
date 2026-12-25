# Getting Started

## Prerequisites

- Python 3.10 or newer
- `data/train.csv` and `data/test.csv` (both are committed)
- Optional: an NVIDIA GPU (CUDA) or Apple Silicon (MPS) to speed up training; CPU works too
- Or Docker

## Clone

```bash
git clone https://github.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python.git
cd Airline-Passenger-Classifier-Python-MLP-Classifier-Python
```

## One command

```bash
chmod +x start.sh
./start.sh          # Linux / macOS
```

```bat
start.bat           :: Windows
```

The scripts create (or rebuild a broken) `.venv/`, install `requirements.txt`, run `python run_experiment.py` and start Streamlit on http://localhost:8501. `start.sh` uses `python3` unless you set the `PYTHON` variable.

## Manual steps

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 run_experiment.py         # grid search, baseline, tuned MLP, Random Forest, plots
streamlit run streamlit_app.py    # dashboard
```

You can also start a run from the dashboard sidebar (**Run the full experiment**).

## Outputs (`results/airline/`)

- `model_comparison.csv` - test metrics of the three models
- `grid_search_results.csv` - best validation F1 macro of each of the 18 configurations
- `run_metadata.json` - device, split sizes, feature count, chosen configurations, class distribution
- `classification_report_mlp_baseline.txt`, `..._mlp_tuned.txt`, `..._random_forest.txt`
- `plots/` - eight PNG figures

A run overwrites the committed files.

![Training and validation loss alongside validation F1-macro across epochs](https://raw.githubusercontent.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/main/results/airline/plots/loss_and_f1_history.png)

## Notebook

`docs/airline_passenger_satisfaction_mlp_project2.ipynb` uses the same `airline_project` package. It is committed without saved outputs.

## Docker

```bash
docker compose -f .tools/docker/docker-compose.yml up --build
```

See [[Deployment]]. There are no tests or lint configuration in the repository.
