# Smart Resume Scorer - Advanced ML System

> **Masters-Level Machine Learning Project**: Production-ready resume-job description matching system with transformer models, ensemble methods, MLOps integration, and explainability.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-green)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-2.8%2B-orange)](https://mlflow.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## Overview

An **enterprise-grade** machine learning system that automatically scores resume-job description compatibility using advanced NLP techniques. Built with production-ready architecture, comprehensive MLOps practices, and explainability features.

### Key Features

**Advanced ML Models**
- **Baseline Model**: TF-IDF + Logistic Regression (fast, interpretable)
- **Transformer Model**: Sentence-BERT embeddings with structured features
- **Ensemble Model**: Weighted voting combining multiple models
- **Model Registry**: Easy switching between models

**Feature Engineering**
- Semantic similarity using Sentence Transformers
- Skill extraction and overlap analysis
- **Advanced Experience Extraction**: Parses EXPERIENCE section dates, handles overlapping ranges, ignores future dates and education dates
- Education level detection (PhD=4, Master=3, Bachelor=2, etc.)
- Certification identification
- Multi-dimensional feature vectors

**MLOps & Experiment Tracking**
- **MLflow** integration for experiment tracking
- Model versioning and registry
- Hyperparameter logging
- Performance metrics tracking
- Model comparison dashboards

**Explainability**
- Feature importance visualization
- SHAP/LIME integration (ready)
- Prediction explanations
- Interpretable model outputs

**Production-Ready API**
- **FastAPI** REST API with auto-generated docs
- Batch scoring endpoint
- Explainability endpoint with detailed feature breakdown
- Health checks and monitoring
- Simple web UI at `/test` endpoint for easy testing
- Rate limiting ready
- Caching support (Redis)

**Interactive Dashboard**
- **Streamlit** web interface
- Real-time scoring
- Model comparison
- Feature analysis
- Batch processing
- Visualizations

**Deployment**
- Docker containerization
- Docker Compose for multi-service setup
- CI/CD pipeline (GitHub Actions)
- Production-ready configuration

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Client Applications                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  Streamlit   │  │   FastAPI    │  │   Jupyter   │      │
│  │   Dashboard  │  │  REST API    │  │  Notebooks   │      │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘      │
└─────────┼─────────────────┼─────────────────┼─────────────┘
          │                 │                 │
          └─────────────────┼─────────────────┘
                            │
          ┌─────────────────┴─────────────────┐
          │      Model Registry & Loader       │
          └─────────────────┬─────────────────┘
                            │
          ┌─────────────────┼─────────────────┐
          │                 │                 │
    ┌─────▼─────┐    ┌──────▼──────┐   ┌──────▼──────┐
    │ Baseline  │    │ Transformer │   │  Ensemble   │
    │  Model    │    │    Model    │   │   Model     │
    └─────┬─────┘    └──────┬──────┘   └──────┬──────┘
          │                 │                 │
          └─────────────────┼─────────────────┘
                            │
          ┌─────────────────┴─────────────────┐
          │     Feature Extraction Engine      │
          │  ┌──────────┐  ┌──────────────┐   │
          │  │ Semantic │  │  Structured  │   │
          │  │Similarity│  │   Features   │   │
          │  └──────────┘  └──────────────┘   │
          └─────────────────┬─────────────────┘
                            │
          ┌─────────────────┴─────────────────┐
          │        MLflow Tracking            │
          │  ┌──────────┐  ┌──────────────┐  │
          │  │Experiments│  │Model Registry│  │
          │  └──────────┘  └──────────────┘  │
          └──────────────────────────────────┘
```

## Tech Stack

### Core ML & NLP
- **scikit-learn**: Traditional ML algorithms
- **transformers**: Hugging Face transformer models
- **sentence-transformers**: Semantic embeddings
- **PyTorch**: Deep learning backend
- **spaCy**: NLP processing
- **NLTK**: Text processing utilities

### MLOps & Experiment Tracking
- **MLflow**: Experiment tracking and model registry
- **Weights & Biases**: Alternative experiment tracking (optional)

### API & Web Framework
- **FastAPI**: High-performance REST API
- **Streamlit**: Interactive dashboard
- **Pydantic**: Data validation
- **Uvicorn**: ASGI server

### Feature Engineering & Explainability
- **SHAP**: Model explainability
- **LIME**: Local interpretability
- **scikit-optimize**: Hyperparameter tuning

### Infrastructure
- **Docker**: Containerization
- **Docker Compose**: Multi-service orchestration
- **Redis**: Caching layer (optional)
- **PostgreSQL/SQLite**: Database (optional)

### Testing & Quality
- **pytest**: Testing framework
- **black**: Code formatting
- **flake8**: Linting
- **mypy**: Type checking

## Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager
- Git

### Quick Start

```bash
# 1. Clone repository
git clone https://github.com/your-username/resume-scorer-ml.git
cd resume-scorer-ml

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download spaCy model
python -m spacy download en_core_web_sm

# 5. Train models (optional - models can be pre-trained)
jupyter notebook notebooks/01_train_baseline.ipynb
# Run all cells to train baseline, transformer, and ensemble models

# 6. Run FastAPI server
uvicorn src.api.app:app --reload
# API available at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
# Simple web UI at http://localhost:8000/test

# 7. Run Streamlit dashboard (in another terminal)
streamlit run streamlit_app.py
# Dashboard available at http://localhost:8501
```

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Access services:
# - API: http://localhost:8000
# - Streamlit: http://localhost:8501
# - Redis: localhost:6379
```

## Usage

### API Endpoints

#### Single Score
```bash
curl -X POST "http://localhost:8000/score" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "5+ years Python, AWS, Docker experience...",
    "job_description": "Looking for senior Python developer with cloud experience..."
  }'
```

Response:
```json
{
  "shortlist_probability": 0.8231,
  "match_score": 0.8231,
  "model_used": "ensemble"
}
```

#### Batch Scoring
```bash
curl -X POST "http://localhost:8000/batch-score" \
  -H "Content-Type: application/json" \
  -d '{
    "pairs": [
      {"resume_text": "...", "job_description": "..."},
      {"resume_text": "...", "job_description": "..."}
    ]
  }'
```

#### Explainability
```bash
curl -X POST "http://localhost:8000/explain" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "...",
    "job_description": "..."
  }'
```

### Web Interface

**Simple Web UI** (Recommended for quick testing):
1. Start API server: `uvicorn src.api.app:app --reload`
2. Access at `http://localhost:8000/test`
3. Features:
   - Easy-to-use form interface
   - Real-time scoring
   - Detailed analysis tab with feature breakdown
   - Model comparison view
   - Visual score display

**Streamlit Dashboard** (Advanced features):
1. Launch dashboard: `streamlit run streamlit_app.py`
2. Access at `http://localhost:8501`
3. Features:
   - **Single Score**: Score individual resume-JD pairs
   - **Model Comparison**: Compare predictions across models
   - **Feature Analysis**: View extracted features and importance
   - **Batch Processing**: Upload CSV for bulk scoring

## Model Performance

| Model | Accuracy | F1 Score | AUC | Inference Time |
|-------|----------|----------|-----|----------------|
| Baseline (TF-IDF + LR) | ~0.92 | ~0.92 | ~0.95 | <50ms |
| Transformer (Sentence-BERT) | ~0.94 | ~0.94 | ~0.97 | ~200ms |
| Ensemble (Weighted) | ~0.95 | ~0.95 | ~0.98 | ~250ms |

*Performance metrics on synthetic dataset (2000 samples, 80/20 split)*

## Project Structure

```
resume-scorer-ml/
├── src/
│   ├── models/
│   │   └── models.py          # ML model definitions
│   ├── features/
│   │   └── extractor.py       # Feature extraction engine
│   ├── api/
│   │   └── app.py             # FastAPI application
│   └── utils/
│       └── mlflow_tracker.py  # MLflow integration
├── notebooks/
│   ├── 01_train_baseline.ipynb    # Model training
│   ├── evaluation/
│   │   └── model_evaluation.ipynb  # Evaluation & comparison
│   └── experiments/
│       └── hyperparameter_tuning.ipynb  # Hyperparameter tuning
├── models/
│   ├── baseline/              # Baseline model artifacts
│   ├── transformer/           # Transformer model artifacts
│   └── ensemble/              # Ensemble model artifacts
├── configs/
│   └── config.yaml            # Configuration file
├── tests/
│   └── test_models.py         # Unit tests
├── data/
│   ├── raw/                   # Raw data
│   └── processed/             # Processed data
├── mlruns/                    # MLflow experiment tracking
├── streamlit_app.py           # Streamlit dashboard
├── utils.py                   # Backward compatibility
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Docker configuration
├── docker-compose.yml         # Multi-service setup
├── .github/workflows/
│   └── ci.yml                 # CI/CD pipeline
└── README.md                  # This file
```

## Experiment Tracking

### MLflow UI

```bash
# Start MLflow UI
mlflow ui --backend-store-uri file:///./mlruns

# Access at http://localhost:5000
```

View experiments, compare models, and track performance metrics.

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html

# View coverage report
open htmlcov/index.html
```

## Results & Performance

### Model Comparison

- **Baseline Model**: Fast inference, good interpretability, ~92% F1
- **Transformer Model**: Better semantic understanding, ~94% F1
- **Ensemble Model**: Best overall performance, ~95% F1

### Key Achievements

- **Multi-Model Architecture**: Seamless switching between models
- **Advanced Feature Engineering**: Semantic + structured features with robust date parsing
- **Production-Ready API**: FastAPI with comprehensive endpoints and web UI
- **MLOps Integration**: MLflow for experiment tracking
- **Explainability**: Detailed feature breakdowns and prediction explanations
- **Robust Experience Extraction**: Handles edge cases (future dates, overlapping ranges, education dates)
- **Scalable Design**: Docker, batch processing, caching ready

## Future Enhancements

- [ ] Real-world dataset collection and annotation
- [ ] Fine-tuned transformer models (BERT, RoBERTa)
- [ ] Advanced ensemble methods (stacking, boosting)
- [ ] Real-time model monitoring and drift detection
- [ ] A/B testing framework
- [ ] Database integration for score persistence
- [ ] Authentication and authorization
- [ ] GraphQL API alternative
- [ ] Multi-language support

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Acknowledgments

- **Hugging Face** for transformer models
- **MLflow** for experiment tracking
- **FastAPI** and **Streamlit** communities
- **scikit-learn** for ML algorithms

---

**Built for the ML community**

*For questions or issues, please open a GitHub issue or contact the maintainers.*
