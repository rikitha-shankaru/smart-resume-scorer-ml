"""
Test suite for resume scorer models and API.
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.models.models import BaselineModel, TransformerModel, EnsembleModel
from src.features.extractor import FeatureExtractor


@pytest.fixture
def sample_data():
    """Sample resume and job description for testing."""
    resume = "Experienced software engineer with 5+ years in Python, AWS, Docker. Worked on microservices."
    jd = "Looking for senior Python developer with cloud experience. Docker and Kubernetes required."
    return resume, jd


@pytest.fixture
def training_data():
    """Generate synthetic training data."""
    from utils import generate_synthetic_data
    resumes, jds, labels = generate_synthetic_data(n_samples=100)
    return resumes, jds, labels


def test_feature_extractor(sample_data):
    """Test feature extraction."""
    extractor = FeatureExtractor()
    resume, jd = sample_data
    
    features = extractor.extract_all_features(resume, jd)
    
    assert 'skill_overlap_ratio' in features
    assert 'semantic_similarity' in features
    assert 'experience_years' in features
    assert features['experience_years'] >= 0


def test_baseline_model(training_data):
    """Test baseline model training and prediction."""
    resumes, jds, labels = training_data
    
    model = BaselineModel()
    model.train(resumes[:80], jds[:80], labels[:80])
    
    score = model.predict_proba(resumes[0], jds[0])
    
    assert 0 <= score <= 1


def test_transformer_model(training_data):
    """Test transformer model training and prediction."""
    resumes, jds, labels = training_data
    
    model = TransformerModel()
    model.train(resumes[:80], jds[:80], labels[:80])
    
    score = model.predict_proba(resumes[0], jds[0])
    
    assert 0 <= score <= 1


def test_ensemble_model(training_data):
    """Test ensemble model."""
    resumes, jds, labels = training_data
    
    model = EnsembleModel()
    model.train(resumes[:80], jds[:80], labels[:80])
    
    score = model.predict_proba(resumes[0], jds[0])
    
    assert 0 <= score <= 1


def test_skill_extraction():
    """Test skill extraction."""
    extractor = FeatureExtractor()
    text = "Python, AWS, Docker, Kubernetes"
    
    skills = extractor.extract_skills(text)
    
    assert len(skills) > 0
    assert 'python' in skills or 'aws' in skills


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

