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
├── notebooks/              # Data exploration and training
├── reports/                # Evaluation and benchmark results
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
├── .gitignore
└── README.md
```

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/mqtuan123/viet_sentinel.git

cd vietsentinel-ai
```

### 2. Set Up the Model

The fine-tuned PhoBERT model is not included in the Git repository due to its large size.

Place the model and tokenizer files in:

```text
models/
└── phobert-base/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer_config.json
    ├── added_tokens.json
    ├── vocab.txt
    └── bpe.codes
```

### 3. Install Dependencies

Create and activate a virtual environment:

**Windows PowerShell:**

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

Install required packages:

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

## Run Locally

The application consists of two services: FastAPI backend and Streamlit dashboard.

### 1. Start FastAPI Backend

Open the first terminal at the project root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

The API loads the fine-tuned PhoBERT model during application startup.

Check API health:

```text
http://localhost:8000/health
```

API documentation:

```text
http://localhost:8000/docs
```

### 2. Start Streamlit Dashboard

Open a second terminal at the project root and activate the virtual environment.

Run:

```bash
python -m streamlit run dashboard/app.py
```

The dashboard connects to FastAPI using:

```text
http://127.0.0.1:8000
```

### 3. Access Application

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

## Run with Docker

### 1. Prerequisites

- Docker Desktop
- Docker Compose

### 2. Build Docker Images

```bash
docker compose build
```

### 3. Start Application

```bash
docker compose up -d
```

Check running containers:

```bash
docker compose ps
```

### 4. View Logs

API:

```bash
docker compose logs -f api
```

Dashboard:

```bash
docker compose logs -f dashboard
```

### 5. Stop Application

```bash
docker compose down
```

**Note:** SQLite data is stored in `storage/vietsentinel.db` and persists when containers are recreated.

## Testing & Benchmarking

Run automated tests:

```bash
python -m pip install pytest
python -m pytest tests/ -v
```

Run API benchmark while the backend is running:

```bash
python reports/api_benchmark.py
```

Benchmark results are saved in:

```text
reports/api_benchmark.csv
```

## License

This project's source code is licensed under the MIT License. See [LICENSE](LICENSE) for details.

Third-party models and datasets are subject to their respective licenses and terms of use.

## Author

Developed as a personal AI Engineering project.