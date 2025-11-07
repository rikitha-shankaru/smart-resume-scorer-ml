# Usage Guide

## Quick Start

### 1. Start the API Server

```bash
# Activate virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Start FastAPI server
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:
- **Web UI**: http://localhost:8000/test (Recommended for testing)
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

### 2. Using the Web Interface

1. Open http://localhost:8000/test in your browser
2. Paste your resume text in the "Resume Text" field
3. Paste the job description in the "Job Description" field
4. Click "Score My Resume"
5. View results in three tabs:
   - **Score Resume**: Overall match score and probability
   - **Detailed Analysis**: Feature breakdown (experience, skills, similarity, etc.)
   - **Compare Models**: Compare predictions across different models

### 3. Using the API Directly

#### Single Score

```bash
curl -X POST "http://localhost:8000/score" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Software Engineer with 3 years experience. TypeScript, React, AWS.",
    "job_description": "Senior Engineer. 5+ years. TypeScript, React, AWS, Docker."
  }'
```

Response:
```json
{
  "match_score": 0.6543,
  "shortlist_probability": 0.6543,
  "model_used": "primary"
}
```

#### Detailed Explanation

```bash
curl -X POST "http://localhost:8000/explain" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Your resume text...",
    "job_description": "Job description text..."
  }'
```

Response includes:
- Feature values (experience, skills, similarity, etc.)
- Primary factors affecting the score
- Detailed breakdown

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

### 4. Using Streamlit Dashboard

```bash
# In a new terminal
streamlit run streamlit_app.py
```

Access at http://localhost:8501

Features:
- Single resume scoring
- Model comparison
- Feature visualizations
- Batch CSV processing

## Understanding the Results

### Match Score
- **0.0 - 0.4**: Low match (may not meet requirements)
- **0.4 - 0.6**: Moderate match (some gaps)
- **0.6 - 0.8**: Good match (strong candidate)
- **0.8 - 1.0**: Excellent match (ideal candidate)

### Feature Breakdown

**Experience Years**
- Extracted from EXPERIENCE section date ranges
- Handles overlapping ranges correctly
- Ignores future dates and education dates

**Semantic Similarity**
- Measures content similarity between resume and job description
- Uses Sentence-BERT embeddings
- Range: 0.0 (no similarity) to 1.0 (very similar)

**Skill Overlap**
- Percentage of job description skills found in resume
- Calculated as: (matched skills) / (total JD skills)

**Education Level**
- 4 = PhD
- 3 = Master's
- 2 = Bachelor's
- 1 = Associate's
- 0 = None detected

**Certifications**
- Count of certifications found (AWS, Google Cloud, etc.)

## Tips for Best Results

1. **Resume Format**: Include a clear EXPERIENCE section with date ranges
   ```
   EXPERIENCE
   Company Name — Role Name Jan 2020 – Dec 2022
   ```

2. **Skills Section**: List technical skills explicitly
   ```
   SKILLS
   Languages: Python, TypeScript, Java
   Cloud: AWS, Azure, GCP
   ```

3. **Education**: Include degree level clearly
   ```
   EDUCATION
   University Name — Master of Science in Computer Science
   ```

4. **Job Description**: More detailed job descriptions yield better matches

## Troubleshooting

### Experience showing incorrect years
- Ensure EXPERIENCE section is clearly labeled
- Use format: "Month Year – Month Year" or "Month Year – Present"
- Avoid future dates in experience section

### Low semantic similarity
- Ensure resume and job description have similar content
- Include relevant keywords from job description in resume

### Model not loading
- Check that models are trained: `jupyter notebook notebooks/01_train_baseline.ipynb`
- Verify model path in `configs/config.yaml`
- Check server logs for errors

### API errors
- Check server is running: `curl http://localhost:8000/health`
- Verify JSON format is correct
- Check browser console for frontend errors

## Advanced Usage

### Changing Models

Edit `configs/config.yaml`:
```yaml
model_type: "baseline"  # Options: baseline, transformer, ensemble
model_path: "models/baseline"
```

Restart the API server.

### MLflow Tracking

View experiment tracking:
```bash
mlflow ui --backend-store-uri file:///./mlruns
```

Access at http://localhost:5000

### Docker Deployment

```bash
docker-compose up --build
```

Services:
- API: http://localhost:8000
- Streamlit: http://localhost:8501
- MLflow: http://localhost:5000

