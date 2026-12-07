# Deployment

There is no hosted version and no CI workflow. The project runs locally with the launcher scripts or with Docker.

## Docker

[`.tools/docker/Dockerfile`](https://github.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/blob/main/.tools/docker/Dockerfile) uses `python:3.12-slim`, installs `requirements.txt` (including PyTorch), runs as a non-root user and exposes 8501 with a health check on `/_stcore/health`. On every start it runs `python run_experiment.py` and then `streamlit run streamlit_app.py` on `0.0.0.0:8501`.

[`.tools/docker/docker-compose.yml`](https://github.com/dawidolko/Airline-Passenger-Classifier-Python-MLP-Classifier-Python/blob/main/.tools/docker/docker-compose.yml) publishes `${APP_PORT:-8501}:8501` and bind-mounts `results/` and `data/` to the host.

```bash
docker compose -f .tools/docker/docker-compose.yml up --build
docker compose -f .tools/docker/docker-compose.yml down
```

Inside the container there is no GPU access configured, so training (18 grid configurations plus two final MLPs) runs on the CPU before the dashboard comes up, and the run overwrites the committed results through the bind mount.

## Environment variables

| Name | Where | Purpose |
| --- | --- | --- |
| `APP_PORT` | compose | Host port for the dashboard (default 8501) |
| `PYTHON` | `start.sh` | Interpreter used to create `.venv` (default `python3`) |
| `STREAMLIT_SERVER_HEADLESS`, `STREAMLIT_BROWSER_GATHER_USAGE_STATS` | Dockerfile | Headless Streamlit without usage stats |
| `PYTHONUNBUFFERED`, `PYTHONDONTWRITEBYTECODE` | Dockerfile | Unbuffered logs, no `.pyc` files |
