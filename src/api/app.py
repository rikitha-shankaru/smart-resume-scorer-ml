"""
Enhanced FastAPI application with batch scoring, explainability, and caching.
"""

import os
import sys
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import yaml
from contextlib import asynccontextmanager

# Optional MLflow import
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("Warning: MLflow not installed. Experiment tracking disabled.")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.models import BaselineModel, TransformerModel, EnsembleModel, ModelRegistry
from src.features.extractor import FeatureExtractor
import numpy as np

# Load config
config_path = Path(__file__).parent.parent.parent / "configs" / "config.yaml"
try:
    with open(config_path) as f:
        config = yaml.safe_load(f)
except FileNotFoundError:
    config = {
        'model_type': 'baseline',
        'model_path': 'models/baseline',
        'mlflow_tracking_uri': 'file:///./mlruns',
        'mlflow_experiment_name': 'resume_scorer',
        'api': {'host': '0.0.0.0', 'port': 8000, 'reload': True}
    }

# Initialize MLflow if available
if MLFLOW_AVAILABLE:
    try:
        mlflow.set_tracking_uri(config.get('mlflow_tracking_uri', 'file:///./mlruns'))
        mlflow.set_experiment(config.get('mlflow_experiment_name', 'resume_scorer'))
    except Exception as e:
        print(f"Warning: Could not initialize MLflow: {e}")

# Initialize model registry
model_registry = ModelRegistry()
feature_extractor = FeatureExtractor()

# Load models
model_type = config.get('model_type', 'ensemble')
model_base_path = Path(__file__).parent.parent.parent / config.get('model_path', 'models/ensemble')

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    try:
        if model_type == 'baseline':
            model_path = model_base_path / "baseline.pkl"
            if model_path.exists():
                model = BaselineModel.load(str(model_path))
                model_registry.register('primary', model)
                print(f"Loaded {model_type} model from {model_path}")
            else:
                print(f"Warning: Model file not found at {model_path}")
        elif model_type == 'transformer':
            model_path = model_base_path / "transformer.pkl"
            if model_path.exists():
                model = TransformerModel.load(str(model_path))
                model_registry.register('primary', model)
                print(f"Loaded {model_type} model from {model_path}")
            else:
                print(f"Warning: Model file not found at {model_path}")
        else:  # ensemble
            baseline_path = model_base_path / "baseline.pkl"
            transformer_path = model_base_path / "transformer.pkl"
            if baseline_path.exists() or transformer_path.exists():
                model = EnsembleModel.load(str(model_base_path))
                model_registry.register('primary', model)
                print(f"Loaded {model_type} model from {model_base_path}")
            else:
                print(f"Warning: Ensemble model files not found at {model_base_path}")
    except Exception as e:
        print(f"Warning: Could not load model: {e}")
        print("Train model first using notebooks/01_train_baseline.ipynb")
    
    yield
    
    # Cleanup on shutdown
    print("Shutting down...")


app = FastAPI(
    title="Smart Resume Scorer API",
    description="""
    ## Resume Job Matching API
    
    **How to Test Your Resume:**
    
    1. Click on **POST /score** endpoint below
    2. Click **"Try it out"** button
    3. Replace the example JSON with your resume and job description
    4. Click **"Execute"** to get your match score
    
    **Example Format:**
    ```json
    {
      "resume_text": "Your resume text here...",
      "job_description": "Job description text here...",
      "model_name": "primary"
    }
    ```
    
    **Quick Tips:**
    - Copy your resume text (paste as plain text, newlines will be handled)
    - Copy the job description
    - The `model_name` is optional (defaults to "primary")
    - Match score ranges from 0.0 (low match) to 1.0 (excellent match)
    
    **Available Endpoints:**
    - `/` or `/test` - Simple web UI for testing resumes
    - `/score` - Score a single resume against a job description
    - `/batch-score` - Score multiple resume-JD pairs at once
    - `/explain` - Get detailed explanation with feature breakdown
    - `/health` - Check if the API is running and models are loaded
    - `/models` - List available models
    
    **Quick Start:**
    - Visit http://localhost:8000/test for the web interface
    - Or use the interactive docs at http://localhost:8000/docs
    """,
    version="2.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class ScoreRequest(BaseModel):
    """Single scoring request."""
    resume_text: str = Field(
        ..., 
        description="Paste your resume text here. Include education, skills, experience, and projects.",
        example="John Doe\nEmail: john@example.com\n\nEducation:\nMaster of Science in Computer Science\n\nSkills: Python, Java, AWS, Docker\n\nExperience:\nSoftware Engineer at XYZ Corp (2020-2023)\n- Developed microservices using Python\n- Deployed applications on AWS"
    )
    job_description: str = Field(
        ..., 
        description="Paste the job description here. Include requirements, skills needed, and job responsibilities.",
        example="We are looking for a Senior Software Engineer with:\n- 5+ years Python experience\n- AWS cloud experience\n- Docker and Kubernetes knowledge\n- Full-stack development experience"
    )
    model_name: Optional[str] = Field(
        None, 
        description="Optional: Model to use. Default is 'primary'. Available: 'primary'",
        example="primary"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "resume_text": "John Doe\nEmail: john@example.com\n\nEducation:\nMaster of Science in Computer Science\n\nSkills: Python, Java, AWS, Docker\n\nExperience:\nSoftware Engineer at XYZ Corp (2020-2023)",
                "job_description": "We are looking for a Senior Software Engineer with Python and AWS experience.",
                "model_name": "primary"
            }
        }


class BatchScoreRequest(BaseModel):
    """Batch scoring request."""
    pairs: List[dict] = Field(..., description="List of resume-JD pairs")


class ScoreResponse(BaseModel):
    """Scoring response."""
    shortlist_probability: float = Field(..., description="Match probability (0-1)")
    match_score: float = Field(..., description="Match score (0-1)")
    model_used: str = Field(..., description="Model used for prediction")


class BatchScoreResponse(BaseModel):
    """Batch scoring response."""
    results: List[dict]
    total_processed: int
    success_count: int


class ExplainResponse(BaseModel):
    """Model explainability response."""
    prediction: float
    explanation: dict
    feature_importance: dict


# Mount static files for simple test interface
static_path = Path(__file__).parent.parent.parent / "static"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

@app.get("/test")
async def test_interface():
    """Simple test interface for resume scoring."""
    html_path = static_path / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return {"message": "Test interface not found. Use /docs for API documentation."}


@app.get("/")
async def root():
    """Root endpoint - shows simple test interface."""
    html_path = static_path / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return {
        "message": "Smart Resume Scorer API",
        "version": "2.0.0",
        "quick_start": "Visit /test for a simple web interface!",
        "endpoints": {
            "test_interface": "/test - Simple web interface (EASIEST WAY)",
            "api_docs": "/docs - Interactive API documentation"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    models_loaded = len(model_registry.list_models()) > 0
    return {
        "status": "healthy" if models_loaded else "degraded",
        "models_loaded": models_loaded,
        "models": model_registry.list_models()
    }


@app.get("/models")
async def list_models():
    """List available models."""
    return {
        "available_models": model_registry.list_models(),
        "current_model": model_type
    }


@app.post("/score", response_model=ScoreResponse)
async def score_resume(request: ScoreRequest):
    """
    Score a single resume against a job description.
    
    **How to Use:**
    1. Click "Try it out" button
    2. Fill in the resume_text and job_description fields
    3. Click "Execute" button
    4. Check the response for your match score (0.0 to 1.0)
    
    **What the Score Means:**
    - **0.8 - 1.0**: Excellent match! Strong candidate for shortlisting
    - **0.6 - 0.8**: Good match. Consider reviewing further
    - **0.4 - 0.6**: Moderate match. May require additional screening
    - **0.0 - 0.4**: Low match. Candidate may not meet requirements
    
    **Example:**
    - Resume: "5+ years Python, AWS, Docker experience"
    - Job Description: "Looking for senior Python developer with cloud experience"
    - Result: Match score around 0.5-0.8 depending on details
    
    Args:
        request: ScoreRequest with resume_text and job_description
        
    Returns:
        ScoreResponse with match probability (0-1 scale)
    """
    try:
        model_name = request.model_name or 'primary'
        model = model_registry.get(model_name)
        
        probability = model.predict_proba(request.resume_text, request.job_description)
        
        return ScoreResponse(
            shortlist_probability=round(probability, 4),
            match_score=round(probability, 4),
            model_used=model_name
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error scoring resume: {str(e)}")


@app.post("/batch-score", response_model=BatchScoreResponse)
async def batch_score_resumes(request: BatchScoreRequest):
    """
    Score multiple resume-JD pairs in batch.
    
    Args:
        request: BatchScoreRequest with list of pairs
        
    Returns:
        BatchScoreResponse with results for all pairs
    """
    try:
        model = model_registry.get('primary')
        results = []
        success_count = 0
        
        for pair in request.pairs:
            try:
                resume_text = pair.get('resume_text', '')
                jd_text = pair.get('job_description', '')
                
                if not resume_text or not jd_text:
                    results.append({
                        "error": "Missing resume_text or job_description",
                        "pair": pair
                    })
                    continue
                
                probability = model.predict_proba(resume_text, jd_text)
                results.append({
                    "shortlist_probability": round(probability, 4),
                    "match_score": round(probability, 4),
                    "resume_text": resume_text[:100] + "..." if len(resume_text) > 100 else resume_text,
                    "job_description": jd_text[:100] + "..." if len(jd_text) > 100 else jd_text
                })
                success_count += 1
            except Exception as e:
                results.append({
                    "error": str(e),
                    "pair": pair
                })
        
        return BatchScoreResponse(
            results=results,
            total_processed=len(request.pairs),
            success_count=success_count
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in batch scoring: {str(e)}")


@app.post("/explain", response_model=ExplainResponse)
async def explain_prediction(request: ScoreRequest):
    """
    Explain model prediction with feature importance.
    
    Args:
        request: ScoreRequest with resume_text and job_description
        
    Returns:
        ExplainResponse with prediction and explanation
    """
    try:
        model = model_registry.get('primary')
        probability = model.predict_proba(request.resume_text, request.job_description)
        
        # Extract features
        features = feature_extractor.extract_all_features(
            request.resume_text,
            request.job_description
        )
        
        # Feature importance (simplified - in production use SHAP/LIME)
        feature_importance = {
            "semantic_similarity": features['semantic_similarity'],
            "skill_overlap": features['skill_overlap_ratio'],
            "experience_years": features['experience_years'],
            "education_level": features['education_level']
        }
        
        explanation = {
            "primary_factors": [
                "Semantic similarity between resume and job description",
                "Technical skills overlap",
                "Years of experience",
                "Education level"
            ],
            "feature_values": features
        }
        
        return ExplainResponse(
            prediction=round(probability, 4),
            explanation=explanation,
            feature_importance=feature_importance
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error explaining prediction: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=config['api']['host'],
        port=config['api']['port'],
        reload=config['api']['reload']
    )

