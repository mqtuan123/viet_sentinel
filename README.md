# VietSentinel AI

**Vietnamese Social Listening & Sentiment Intelligence Platform**

An end-to-end NLP application for Vietnamese sentiment analysis using fine-tuned PhoBERT. The system provides REST APIs, prediction history, and an interactive analytics dashboard.

## Tech Stack

- **Language:** Python
- **Model:** PhoBERT-base, PyTorch, Hugging Face Transformers
- **Backend:** FastAPI, Uvicorn
- **Database:** SQLite
- **Dashboard:** Streamlit, Pandas, Plotly
- **Deployment:** Docker, Docker Compose

## Project Structure

```text
vietsentinel-ai/
│
├── api/                    # FastAPI backend and model service
├── configs/                # Configuration files
├── dashboard/              # Streamlit dashboard
├── database/               # SQLite database and schema
├── data/
│   ├── raw/                # Original datasets
│   └── processed/          # Processed datasets
├── models/
│   └── phobert-base/       # Fine-tuned PhoBERT model
├── notebooks/              # Data exploration and model training
├── reports/                # Evaluation metrics and benchmark results
├── src/
│   └── preprocessing/      # Vietnamese text preprocessing
├── storage/                # SQLite database storage
├── tests/                  # Automated tests
│
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── .dockerignore
├── .env.example
└── README.md
```

## Installation & Deployment

### 1. Prerequisites

- [Git](https://git-scm.com/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)

### 2. Clone Repository

```bash
git clone https://github.com/mqtuan123/viet_sentinel.git

cd vietsentinel-ai
```

### 3. Set Up the Model

The fine-tuned PhoBERT model weights are not included in the Git repository due to their large size.

Download the model and tokenizer files, then place them in:

```text
models/phobert-base/
```

Required files include:

```text
config.json
model.safetensors
tokenizer_config.json
added_tokens.json
vocab.txt
bpe.codes
```

### 4. Build Docker Images

```bash
docker compose build
```

### 5. Start Application

```bash
docker compose up -d
```

Check running containers:

```bash
docker compose ps
```

### 6. Access Application

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

### 7. View Logs

```bash
docker compose logs -f api
```

```bash
docker compose logs -f dashboard
```

### 8. Stop Application

```bash
docker compose down
```

**Note:** SQLite data is stored in `storage/vietsentinel.db` and persisted on the host machine when containers are recreated.

## Testing

Run automated tests:

```bash
python -m pytest tests/ -v
```

Run API benchmark while the application is running:

```bash
python reports/api_benchmark.py
```

## Author

Developed as a personal AI Engineering project.
